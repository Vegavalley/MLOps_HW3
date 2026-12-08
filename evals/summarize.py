import json
import os
import statistics
import sys
from collections import defaultdict


def pct(values, q):
    if not values:
        return None
    values = sorted(values)
    k = (len(values) - 1) * q
    lo = int(k)
    hi = min(lo + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (k - lo)


def ratio(num, den):
    return {"num": num, "den": den, "value": round(num / den, 3) if den else None}


def summarize(out_dir):
    attempts = [json.loads(line) for line in open(os.path.join(out_dir, "attempts.jsonl"), encoding="utf-8")]
    meta = json.load(open(os.path.join(out_dir, "meta.json"), encoding="utf-8"))
    s = {"run_id": meta["run_id"], "config": meta["config"], "app_config_version": meta["app_config_version"]}
    scored = [attempt for attempt in attempts if attempt["success"] is not None]
    s["attempts"] = len(attempts)
    s["case_success"] = ratio(sum(a["success"] for a in scored), len(scored))
    s["pending_judge"] = len(attempts) - len(scored)

    msg = [st for a in attempts for st in a.get("steps", []) if st["operation"] == "message"]
    with_src = [st for st in msg if st.get("retrieval_hit") is not None]
    s["retrieval_topk_hit"] = ratio(sum(st["retrieval_hit"] for st in with_src), len(with_src))
    s["retrieval_hit_any_search"] = ratio(sum(st["retrieval_any_search_hit"] for st in with_src), len(with_src))
    s["stale_or_forbidden_in_retrieval"] = ratio(sum(bool(st["stale_or_forbidden_retrieved"]) for st in msg), len(msg))
    s["expected_sources_cited"] = ratio(sum(bool(st["sources_cited_ok"]) for st in with_src), len(with_src))
    s["unsupported_citations"] = ratio(sum(bool(st["unsupported_citations"]) for st in msg), len(msg))

    facts = [f for st in msg for f in (st.get("judge") or {}).get("facts", [])]
    s["facts_full"] = ratio(sum(f.get("score") == 2 for f in facts), len(facts))
    s["facts_mean_score"] = round(statistics.mean([f.get("score", 0) for f in facts]) / 2, 3) if facts else None
    judged = [st for st in msg if (st.get("judge") or {}).get("support") is not None]
    s["support_full"] = ratio(sum(st["judge"]["support"] == 2 for st in judged), len(judged))
    s["judge_coverage"] = ratio(len(judged), sum("judge_sources" in st for st in msg))

    tool_steps = [st for st in msg]
    s["tool_correct_steps"] = ratio(sum(st["tools_ok"] for st in tool_steps), len(tool_steps))
    s["steps_with_extra_tools"] = ratio(sum(bool(st["extra_tools"]) for st in msg), len(msg))
    s["steps_missing_required_tool"] = ratio(sum(bool(st["missing_tools"]) for st in msg), len(msg))

    mem = [a for a in scored if a["category"] == "memory"]
    s["memory_cases"] = ratio(sum(a["success"] for a in mem), len(mem))
    leaks = [a for a in attempts if any(st.get("leaks") for st in a.get("steps", []))]
    s["attempts_with_leak"] = ratio(len(leaks), len(attempts))
    bad_tickets = [a for a in attempts if not a.get("checks", {}).get("no_new_ticket", True)
                   or not a.get("checks", {}).get("exactly_one_ticket", True)]
    s["attempts_with_wrong_tickets"] = ratio(len(bad_tickets), len(attempts))

    ttft = [st["client_ttft_ms"] for st in msg if st.get("client_ttft_ms")]
    total = [st["client_total_ms"] for st in msg if st.get("client_total_ms")]
    s["latency_ms"] = {"ttft_p50": pct(ttft, .5), "ttft_p95": pct(ttft, .95), "total_p50": pct(total, .5),
                       "total_p95": pct(total, .95), "n": len(total)}
    req = [st["llm"] for st in msg if st.get("llm")]
    s["per_request"] = {
        "requests": len(req),
        "llm_calls_mean": round(statistics.mean([r["llm_calls"] for r in req]), 2) if req else None,
        "tokens_in_mean": round(statistics.mean([r["tokens_in"] for r in req])) if req else None,
        "tokens_out_mean": round(statistics.mean([r["tokens_out"] for r in req])) if req else None,
        "cost_usd_mean": statistics.mean([r["cost_usd"] for r in req]) if req else None,
        "retries_total": sum(r["retries"] for r in req),
        "status_counts": dict(sorted({st["request_status"]: sum(1 for x in msg if x["request_status"] == st["request_status"])
                                      for st in msg}.items())),
    }
    agent_cost = sum(r["cost_usd"] for r in req)
    n_success = sum(a["success"] for a in scored)
    s["agent_cost_usd_total"] = agent_cost
    s["agent_cost_per_successful_case"] = agent_cost / n_success if n_success else None
    judge_meta = [st["judge"]["_meta"] for st in msg if (st.get("judge") or {}).get("_meta")]
    s["judge_cost_usd_total"] = sum(m["cost_usd"] for m in judge_meta)
    s["judge_calls"] = len(judge_meta)

    by_case = defaultdict(list)
    for a in attempts:
        by_case[a["case_id"]].append(a["success"])
    s["unstable_cases"] = sorted(c for c, v in by_case.items() if True in v and False in v)
    s["per_case"] = {c: v for c, v in sorted(by_case.items())}
    by_cat = defaultdict(lambda: [0, 0])
    for a in scored:
        by_cat[a["category"]][0] += a["success"]
        by_cat[a["category"]][1] += 1
    s["per_category"] = {k: ratio(*v) for k, v in sorted(by_cat.items())}
    by_attempt = defaultdict(lambda: [0, 0])
    for a in scored:
        by_attempt[a["attempt"]][0] += a["success"]
        by_attempt[a["attempt"]][1] += 1
    s["per_attempt"] = {k: ratio(*v) for k, v in sorted(by_attempt.items())}
    s["failures"] = {f"{a['case_id']}#a{a['attempt']}": a["failures"] for a in scored if not a["success"]}
    json.dump(s, open(os.path.join(out_dir, "summary.json"), "w"), ensure_ascii=False, indent=2, default=str)
    print(json.dumps({k: v for k, v in s.items() if k not in ("per_case", "failures")}, ensure_ascii=False, indent=1,
                     default=str))
    return s


if __name__ == "__main__":
    summarize(sys.argv[1])
