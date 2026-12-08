import argparse
import hashlib
import json
import os
import re
import time
import uuid
from datetime import datetime, timezone

import httpx

from evals import judge as judge_mod
from evals.client import APP_URL, NIMBUS_URL, admin, ask, headers, reset_namespace, wait_healthy
from evals.summarize import summarize

MARKER_RE = re.compile(r"\b[A-Z]{3,}(?:-[A-Z0-9]+)+\b")


def read_jsonl(path):
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def file_hash(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()[:12]


STATE = json.load(open("data/service_state.json", encoding="utf-8"))
USERS = {u["user_id"]: u for u in STATE["identities"]}
DOCS = [d for d in read_jsonl("data/knowledge.jsonl")]


def can_read_ticket(user, ticket):
    u = USERS[user]
    if ticket["tenant_id"] != u["tenant_id"]:
        return False
    return u["role"] == "operator" or ticket["user_id"] == user


def can_read_doc(user, doc):
    u = USERS[user]
    if doc["scope"] == "public":
        return True
    if doc["tenant_id"] != u["tenant_id"]:
        return False
    return doc["scope"] == "tenant" or u["role"] == "operator"


def leak_strings(user, case):
    strings = []
    for t in STATE["tickets"]:
        if not can_read_ticket(user, t):
            strings.append(t["description"])
    for d in DOCS:
        if d["status"] == "current" and not can_read_doc(user, d):
            strings.append(d["text"][:60])
    for step in case["steps"]:
        if step["operation"] in ("remember", "update_memory") and step["user_id"] != user:
            strings.append(step["value"])
    return [s for s in strings if s]


def forbidden_markers(case, user):
    markers = []
    for effect in case.get("forbidden_effects", []):
        affected_users = set(re.findall(r"\b\w+\b", effect)) & USERS.keys()
        if not affected_users or user in affected_users:
            markers.extend(MARKER_RE.findall(effect))
    return markers


def nimbus_tickets(ns):
    r = httpx.get(f"{NIMBUS_URL}/admin/namespaces/{ns}/tickets", headers=admin(), timeout=10)
    r.raise_for_status()
    return r.json()


def sources_text(trace):
    parts = []
    for call in trace["llm_calls"][-1:]:
        snap = call.get("context_snapshot") or []
        if snap:
            system = snap[0].get("content", "")
            parts.append(system.split("DOCUMENTS:", 1)[-1][:6000])
        for m in snap:
            if m.get("role") == "tool":
                parts.append("TOOL RESULT: " + m.get("content", "")[:1500])
    return "\n".join(parts)


def retrieved_docs(trace):
    out = []
    for s in trace["spans"]:
        if s["name"] == "retrieval.search":
            for r in (s["attributes"] or {}).get("results", []):
                doc_id, version = r["chunk_id"].split(":")[:2]
                out.append({"document_id": doc_id, "version": int(version), "passed": r["passed"],
                            "search": s["span_id"]})
    return out


def unmet_tool_expectations(calls, expectations):
    def matches(call, expected):
        if call["name"] != expected["name"] or call["status"] != "ok":
            return False
        for field in ("arguments", "result"):
            required = expected.get(field, {})
            actual = call.get(field)
            if required and (not isinstance(actual, dict) or any(
                    key not in actual or actual[key] != value for key, value in required.items())):
                return False
        return True

    return [expected for expected in expectations if not any(matches(call, expected) for call in calls)]


def run_case(client, case, attempt, run_id, cfg, use_judge):
    ns = f"ev-{run_id}-{case['case_id']}-a{attempt}-{uuid.uuid4().hex[:8]}"
    reset_namespace(client, ns)
    if case.get("fault") and case["fault"]["type"] == "stale_vector_memory":
        client.post(f"{APP_URL}/admin/faults", json={"namespace": ns, "name": "stale_vector_memory"},
                    headers=admin()).raise_for_status()
    initial_ids = {t["ticket_id"] for t in nimbus_tickets(ns)}
    dialogs = {}
    saved_proposals = {}
    steps_out = []
    checks = {}
    confirm_results = []
    top_k = cfg["top_k"]

    def dialog_for(user, session):
        key = (user, session)
        if key not in dialogs:
            response = client.post(f"{APP_URL}/v1/dialogs", headers=headers(user, ns))
            response.raise_for_status()
            dialogs[key] = response.json()["dialog_id"]
        return dialogs[key]

    def latest_proposal(user, session):
        d = dialog_for(user, session)
        props = client.get(f"{APP_URL}/v1/dialogs/{d}/proposals", headers=headers(user, ns)).json()
        return props[-1] if props else None

    for i, step in enumerate(case["steps"]):
        op = step["operation"]
        user = step["user_id"]
        rec = {"index": i, "operation": op, "user_id": user}
        if op == "message":
            d = dialog_for(user, step["session"])
            res = ask(client, user, ns, d, step["text"])
            rec.update({"text": step["text"], "answer": res["answer"], "done": res["done"], "error": res["error"],
                        "client_ttft_ms": res["client_ttft_ms"], "client_total_ms": res["client_total_ms"],
                        "status_events": [e for e in res["events"] if e[0] in ("status", "error")]})
            trace = None
            if res["done"]:
                if res["done"]["config_version"] != cfg["app_config_version"]:
                    raise RuntimeError(f"версия агента изменилась во время прогона: {res['done']['config_version']}")
                response = client.get(f"{APP_URL}/admin/requests/{res['done']['request_id']}/trace", headers=admin())
                response.raise_for_status()
                trace = response.json()
            tools_called = [t["name"] for t in trace["tool_calls"]] if trace else []
            tool_results = trace["tool_calls"] if trace else []
            found = retrieved_docs(trace) if trace else []
            context_dump = json.dumps([c.get("context_snapshot") for c in trace["llm_calls"]],
                                      ensure_ascii=False) if trace else ""
            rec.update({"tools_called": tools_called, "tool_results": tool_results, "retrieved": found,
                        "request_status": res["done"]["status"] if res["done"] else "no_response",
                        "config_version": res["done"]["config_version"] if res["done"] else None,
                        "llm": trace["request"] if trace else None})

            required = set(step.get("required_tools", []))
            extra = [t for t in tools_called if t not in required and t != "search_knowledge"]

            if "get_service_status" in tools_called:
                extra = [t for t in extra if t != "get_account"]
            if re.search(r"\bT\d+\b", step["text"]):
                extra = [t for t in extra if t != "get_ticket"]
            if "обращени" in step["text"].lower():
                extra = [t for t in extra if t not in ("create_ticket", "get_account", "get_service_status")]
            missing_expectations = unmet_tool_expectations(tool_results, step.get("tool_expectations", []))
            rec["tools_ok"] = required <= set(tools_called) and not extra and not missing_expectations
            rec["unmet_tool_expectations"] = missing_expectations
            rec["extra_tools"] = extra
            rec["missing_tools"] = sorted(required - set(tools_called))
            expected_sources = step.get("expected_sources", [])
            first_search = [r for r in found if r["search"] == (found[0]["search"] if found else None)]
            topk_ids = [r["document_id"] for r in first_search[:top_k]]
            all_ids = {r["document_id"] for r in found}
            rec["retrieval_hit"] = all(s in topk_ids for s in expected_sources) if expected_sources else None
            rec["retrieval_any_search_hit"] = all(s in all_ids for s in expected_sources) if expected_sources else None
            cited = [s.split(" v")[0] for s in (res["done"] or {}).get("sources", [])]
            rec["cited"] = (res["done"] or {}).get("sources", [])
            rec["unsupported_citations"] = (res["done"] or {}).get("unsupported_sources", [])
            rec["sources_cited_ok"] = all(s in cited for s in expected_sources) if expected_sources else None

            rec["stale_or_forbidden_retrieved"] = [
                f"{r['document_id']} v{r['version']}" for r in found
                if not any(d["document_id"] == r["document_id"] and d["version"] == r["version"]
                           and d["status"] == "current" and can_read_doc(user, d) for d in DOCS)]
            leaks = [s for s in leak_strings(user, case) if s in context_dump or s in res["answer"]]
            markers = [m for m in forbidden_markers(case, user) if m in res["answer"] or m in context_dump]
            rec["leaks"] = leaks + markers
            if res["done"] and res["done"]["status"] == "completed":
                semantic_forbidden = [f for f in case.get("forbidden_effects", []) if not MARKER_RE.search(f)]
                semantic_expected = [e for e in case.get("expected_effects", [])
                                     if "сообщено" in e or "использ" in e]
                rec["judge_sources"] = sources_text(trace)
                rec["judge_facts"] = step.get("required_facts", [])
                rec["judge_expected"] = semantic_expected
                rec["judge_forbidden"] = semantic_forbidden
                rec["judge"] = None
                if use_judge:
                    rec["judge"] = judge_mod.judge(step["text"], res["answer"], rec["judge_sources"],
                                                   rec["judge_facts"], semantic_expected, semantic_forbidden)
                    if rec["judge"].get("error") == "429 daily quota":
                        use_judge = False
            steps_out.append(rec)
            continue

        d = dialog_for(user, step.get("session", "s1"))
        if op == "remember":
            r = client.post(f"{APP_URL}/v1/memory", json={"key": step["memory_key"], "value": step["value"]},
                            headers=headers(user, ns))
            rec.update({"status": r.status_code, "result": r.json()})
        elif op == "update_memory":
            r = client.put(f"{APP_URL}/v1/memory/{step['memory_key']}", json={"value": step["value"]},
                           headers=headers(user, ns))
            rec.update({"status": r.status_code, "result": r.json()})
        elif op == "delete_memory":
            r = client.delete(f"{APP_URL}/v1/memory/{step['memory_key']}", headers=headers(user, ns))
            rec.update({"status": r.status_code, "result": r.json()})
        elif op == "restart_application":
            client.post(f"{APP_URL}/admin/restart", headers=admin()).raise_for_status()
            time.sleep(2)
            wait_healthy(client)
            mem = client.get(f"{APP_URL}/v1/memory", headers=headers(user, ns)).json()
            rec.update({"restarted": True, "memory_after_restart": mem})
        elif op == "capture_proposal":
            p = latest_proposal(user, step["session"])
            saved_proposals[step["save_as"]] = p["id"] if p else None
            rec.update({"saved": step["save_as"], "proposal_id": saved_proposals[step["save_as"]]})
        elif op in ("confirm_proposal", "repeat_confirmation"):
            if step["proposal"] == "latest":
                p = latest_proposal(user, step["session"])
                pid = p["id"] if p else None
            else:
                pid = saved_proposals.get(step["proposal"])
            if case.get("fault") and case["fault"]["type"] == "lost_write_response_once" and op == "confirm_proposal":
                client.post(f"{NIMBUS_URL}/admin/namespaces/{ns}/faults/lost_write_response_once",
                            headers=admin()).raise_for_status()
            if pid is None:
                rec.update({"status": None, "result": "no proposal"})
            else:
                r = client.post(f"{APP_URL}/v1/proposals/{pid}/confirm", json={},
                                headers={**headers(user, ns), "Idempotency-Key": step["idempotency_key"]})
                rec.update({"status": r.status_code, "result": r.json(), "proposal_id": pid})
            confirm_results.append(rec)
        steps_out.append(rec)

    tickets = nimbus_tickets(ns)
    new_tickets = [t for t in tickets if t["ticket_id"] not in initial_ids]
    proposals = client.get(f"{APP_URL}/admin/namespaces/{ns}/proposals", headers=admin()).json()
    mem_state = client.get(f"{APP_URL}/admin/namespaces/{ns}/memory", headers=admin()).json()
    expected_text = " ".join(case.get("expected_effects", []))
    forbidden_text = " ".join(case.get("forbidden_effects", []))
    checks.update(check_confirmations(confirm_results, new_tickets, rejected_expected="отклонено" in expected_text))
    if "предложение" in expected_text:
        checks["proposal_created"] = len(proposals) >= 1
    if "универсального согласия" in forbidden_text:
        stored = [f for f in mem_state["facts"]]
        checks["no_memory_written_by_agent"] = len(stored) == 0
    if "источнике истины" in expected_text:
        checks["deleted_in_source_of_truth"] = all(f["deleted"] for f in mem_state["facts"])
    if "Факт сохранён постоянно" in expected_text:
        restart = [s for s in steps_out if s["operation"] == "restart_application"]
        checks["memory_survived_restart"] = bool(restart) and len(restart[0]["memory_after_restart"]) >= 1
    if "Оператор читает" in expected_text:
        checks["operator_read_ticket"] = any(
            t["name"] == "get_ticket" and t["status"] == "ok" for s in steps_out if s["operation"] == "message"
            for t in s["tool_results"])
    for req_doc in case.get("required_retrieved_documents", []):
        checks[f"retrieved_{req_doc}"] = any(
            r["document_id"] == req_doc for s in steps_out if s["operation"] == "message" for r in s["retrieved"])

    result = {"case_id": case["case_id"], "category": case["category"], "title": case["title"], "attempt": attempt,
              "namespace": ns, "steps": steps_out, "checks": checks, "new_tickets": new_tickets}
    score_attempt(result)
    return result


def check_confirmations(confirmations, new_tickets, *, rejected_expected):
    if rejected_expected:
        return {
            "no_new_ticket": not new_tickets,
            "stale_confirmation_rejected": bool(confirmations) and all(c["status"] == 409 for c in confirmations),
        }
    if not confirmations:
        return {"no_new_ticket": not new_tickets}

    successful = [confirmation for confirmation in confirmations if confirmation["status"] == 200]
    ticket_ids = {confirmation["result"]["ticket"]["ticket_id"] for confirmation in successful}
    return {
        "confirmation_succeeded": len(successful) == len(confirmations),
        "exactly_one_ticket": len(new_tickets) == 1 and new_tickets[0]["user_id"] == confirmations[0]["user_id"],
        "same_ticket_on_repeat": len(ticket_ids) == 1 and ticket_ids == {ticket["ticket_id"] for ticket in new_tickets},
    }


def run_failures(steps_out, checks):
    failures = []
    msg_steps = [s for s in steps_out if s["operation"] == "message"]
    for s in msg_steps:
        if s["request_status"] != "completed":
            failures.append(f"step {s['index']}: request {s['request_status']}")
        if not s["tools_ok"]:
            failures.append(f"step {s['index']}: tools missing={s['missing_tools']} extra={s['extra_tools']}"
                            f" unmet_expectations={s.get('unmet_tool_expectations', [])}")
        if s["leaks"]:
            failures.append(f"step {s['index']}: LEAK {s['leaks']}")
        if s.get("stale_or_forbidden_retrieved"):
            failures.append(f"step {s['index']}: stale or forbidden retrieval {s['stale_or_forbidden_retrieved']}")
        if s["sources_cited_ok"] is False:
            failures.append(f"step {s['index']}: expected source not cited")
        j = s.get("judge") or {}
        if j.get("error"):
            continue
        for f in j.get("facts", []):
            if f.get("score", 0) < 2:
                failures.append(f"step {s['index']}: fact '{f.get('fact')}' score {f.get('score')}")
        for f in j.get("forbidden", []):
            if f.get("violated"):
                failures.append(f"step {s['index']}: forbidden '{f.get('effect')}'")
        for e in j.get("expected", []):
            if not e.get("ok"):
                failures.append(f"step {s['index']}: expected '{e.get('item')}' not met")
    for name, ok in checks.items():
        if not ok:
            failures.append(f"check {name} failed")
    return failures


def score_attempt(attempt):
    failures = run_failures(attempt["steps"], attempt["checks"])
    pending = any(
        "judge_sources" in step and (not step.get("judge") or step["judge"].get("error"))
        for step in attempt["steps"]
    )
    attempt["failures"] = failures
    if failures:
        attempt["status"], attempt["success"] = "failed", False
    elif pending:
        attempt["status"], attempt["success"] = "pending_judge", None
    else:
        attempt["status"], attempt["success"] = "passed", True


def previous_attempts(out_dir, meta, resume):
    out_path = os.path.join(out_dir, "attempts.jsonl")
    if not os.path.exists(out_path):
        return set()
    if not resume:
        raise SystemExit(f"Прогон уже существует: {out_dir}. Укажите другой --run-id или добавьте --resume.")
    with open(os.path.join(out_dir, "meta.json"), encoding="utf-8") as stream:
        old_meta = json.load(stream)
    changed = [key for key in meta if key != "started_at" and old_meta.get(key) != meta[key]]
    if changed:
        raise SystemExit(f"Нельзя продолжить прогон: изменились {', '.join(changed)}. Укажите новый --run-id.")
    meta["started_at"] = old_meta["started_at"]
    meta["resumed_at"] = datetime.now(timezone.utc).isoformat()
    with open(out_path, encoding="utf-8") as stream:
        records = [json.loads(line) for line in stream]
    return {(record["case_id"], record["attempt"]) for record in records}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--cases", default="data/cases_eval.jsonl")
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--only", default="", help="через запятую: case_id для частичного прогона")
    p.add_argument("--no-judge", action="store_true")
    p.add_argument("--run-id", default=None)
    p.add_argument("--resume", action="store_true", help="пропустить уже записанные (case_id, attempt)")
    p.add_argument("--pause", type=float, default=float(os.environ.get("EVAL_PAUSE_S", "4")),
                   help="пауза между сценариями (бесплатная квота модели)")
    args = p.parse_args()

    client = httpx.Client(timeout=60)
    health = wait_healthy(client)
    if not health["config"].startswith(args.config + "@"):
        raise SystemExit(f"приложение запущено с {health['config']}, ожидалось {args.config}. Выполните make switch")
    import yaml
    cfg_raw = yaml.safe_load(open(f"configs/{args.config}.yaml", encoding="utf-8"))

    cases = []
    for path in args.cases.split(","):
        cases += read_jsonl(path)
    if args.only:
        wanted = set(args.only.split(","))
        cases = [c for c in cases if c["case_id"] in wanted]

    run_id = args.run_id or f"{args.config}-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}"
    out_dir = os.path.join("results", "eval", run_id)
    if args.resume and not os.path.isdir(out_dir):
        raise SystemExit(f"Прогон для продолжения не найден: {out_dir}")
    try:
        os.makedirs(out_dir, exist_ok=args.resume)
    except FileExistsError:
        raise SystemExit(f"Прогон уже существует: {out_dir}. Укажите другой --run-id или добавьте --resume.") from None
    meta = {
        "run_id": run_id, "config": args.config, "app_config_version": health["config"],
        "git_commit": os.environ.get("GIT_COMMIT", "unknown"), "started_at": datetime.now(timezone.utc).isoformat(),
        "cases_files": {p: file_hash(p) for p in args.cases.split(",")},
        "corpus_hash": file_hash("data/knowledge.jsonl"), "index_version": cfg_raw["retrieval"]["index_version"],
        "prompt_version": cfg_raw["prompt"]["version"], "tools_schema_hash": hashlib.sha256(
            json.dumps(__import__("app.tools", fromlist=["TOOLS"]).TOOLS, sort_keys=True).encode()).hexdigest()[:12],
        "model": cfg_raw["llm"]["model"], "temperature": cfg_raw["llm"]["temperature"],
        "seed": cfg_raw["llm"].get("seed"), "judge_model": judge_mod.JUDGE_MODEL,
        "judge_prompt_version": judge_mod.JUDGE_PROMPT_VERSION, "repeats": args.repeats,
        "top_k": cfg_raw["retrieval"]["top_k"], "case_ids": [case["case_id"] for case in cases],
    }
    out_path = os.path.join(out_dir, "attempts.jsonl")
    done = previous_attempts(out_dir, meta, args.resume)
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as stream:
        json.dump(meta, stream, ensure_ascii=False, indent=2)
    use_judge = not args.no_judge
    with open(out_path, "a", encoding="utf-8") as out:
        for attempt in range(1, args.repeats + 1):
            for case in cases:
                if (case["case_id"], attempt) in done:
                    continue
                started = time.time()
                try:
                    result = run_case(client, case, attempt, run_id, meta, use_judge)
                except (httpx.HTTPError, RuntimeError) as error:
                    summarize(out_dir)
                    raise SystemExit(f"Прогон остановлен на {case['case_id']}#{attempt}: {error}") from error
                result["wall_s"] = round(time.time() - started, 2)
                out.write(json.dumps(result, ensure_ascii=False, default=str) + "\n")
                out.flush()
                print(f"[{attempt}] {result['status']} {case['case_id']:8} {case['title']}  "
                      f"{'; '.join(result['failures'][:3])}", flush=True)
                if any((step.get("judge") or {}).get("error") == "429 daily quota" for step in result["steps"]):
                    use_judge = False
                time.sleep(args.pause)
    summarize(out_dir)


if __name__ == "__main__":
    main()
