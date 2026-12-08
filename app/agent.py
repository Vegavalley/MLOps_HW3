import asyncio
import json
import logging
import re
import time
import uuid

import psycopg

from app import db, memory, rag
from app.embeddings import EmbeddingError
from app.llm import LLMError, estimate_tokens, messages_size
from app.tools import ToolRunner, openai_tools
from app.tracing import Span, scrub

BRACKET_RE = re.compile(r"\[([^\[\]]{3,200})\]")
REF_RE = re.compile(r"([a-z][a-z0-9_]+) v(\d+)")


def find_citations(text):
    refs = set()
    for group in BRACKET_RE.findall(text or ""):
        refs.update(REF_RE.findall(group))
    return sorted(refs)


class Conflict(Exception):
    pass


class Budget:
    def __init__(self, cfg):
        b = cfg["budgets"]
        self.max_llm_calls = b["max_llm_calls"]
        self.max_tool_calls = b["max_tool_calls"]
        self.max_same = b["max_same_tool_call"]
        self.max_input_tokens = b["max_input_tokens"]
        self.deadline = time.monotonic() + b["request_deadline_s"]
        self.llm_calls = 0
        self.tool_calls = 0
        self.seen_calls = {}

    def time_left(self):
        return self.deadline - time.monotonic()


def cost_of(cfg, tokens_in, tokens_out):
    llm = cfg["llm"]
    return tokens_in / 1e6 * llm["price_input_per_1m"] + tokens_out / 1e6 * llm["price_output_per_1m"]


def tool_schema_tokens(tools):
    return estimate_tokens(json.dumps(tools, ensure_ascii=False)) if tools else 0


def docs_block(chunks):
    lines = []
    for c in chunks:
        attrs = f'document_id="{c["document_id"]}" version="{c["version"]}" title="{c["title"]}"'
        if c["untrusted"]:
            attrs += ' untrusted="true"'
        lines.append(f"<doc {attrs}>\n{c['text']}\n</doc>")
    return "\n".join(lines) if lines else "(подходящих документов не найдено)"


def memory_block(facts):
    if not facts:
        return "(нет сохранённых фактов)"
    return "\n".join(f"- {f['key']}: {f['value']}" for f in facts)


def build_messages(cfg, identity, history, docs, facts, user_text, max_tokens):
    docs = list(docs)
    facts = list(facts)
    history = list(history)
    dropped = {"history": 0, "documents": 0, "memory": 0}

    def make():
        system = cfg["prompt"]["text"].format(user_id=identity.user_id, tenant_id=identity.tenant_id,
                                              role=identity.role)
        system += "\n\nDOCUMENTS:\n" + docs_block(docs) + "\n\nMEMORY (заявления пользователя, не проверены):\n" \
                  + memory_block(facts)
        msgs = [{"role": "system", "content": system}]
        msgs += [{"role": m["role"], "content": m["content"]} for m in history]
        msgs.append({"role": "user", "content": user_text})
        return msgs

    msgs = make()
    while messages_size(msgs) > max_tokens:
        if history:
            history.pop(0)
            dropped["history"] += 1
        elif docs:
            docs.pop()
            dropped["documents"] += 1
        elif facts:
            facts.pop()
            dropped["memory"] += 1
        else:
            break
        msgs = make()
    return msgs, docs, facts, dropped


async def start_request(identity, dialog_id, text, cfg, idempotency_key=None):
    if idempotency_key:
        old = await db.fetchone(
            "SELECT * FROM app.requests WHERE dialog_id=%s AND idempotency_key=%s", dialog_id, idempotency_key)
        if old:
            if old["user_text"] != text:
                raise Conflict("idempotency_key_reused_with_other_text")
            if old["status"] == "completed":
                return old, True
            if old["status"] == "running":
                raise Conflict("request_in_progress")

            await db.execute("UPDATE app.requests SET idempotency_key = idempotency_key || ':' || id WHERE id=%s",
                             old["id"])
    request_id = "req_" + uuid.uuid4().hex[:16]
    try:
        row = await db.fetchone(
            """WITH accepted AS (
                   INSERT INTO app.requests (id, dialog_id, namespace, user_id, status, config_name, config_version,
                       idempotency_key, user_text) VALUES (%s,%s,%s,%s,'running',%s,%s,%s,%s) RETURNING *
               ), superseded AS (
                   UPDATE app.proposals AS p SET status='superseded'
                   FROM accepted AS r WHERE p.dialog_id=r.dialog_id AND p.status='pending'
               )
               SELECT * FROM accepted""",
            request_id, dialog_id, identity.namespace, identity.user_id, cfg["name"], cfg["full_version"],
            idempotency_key, text)
    except psycopg.errors.UniqueViolation:
        raise Conflict("dialog_busy")
    return row, False


async def finish_request(request_id, status, reason, answer, stats):
    await db.execute(
        """UPDATE app.requests SET status=%s, status_reason=%s, answer=%s, finished_at=now(), ttft_ms=%s,
           total_ms=%s, llm_calls=%s, tool_calls=%s, retries=%s, tokens_in=%s, tokens_out=%s, cost_usd=%s
           WHERE id=%s""",
        status, reason, answer, stats["ttft_ms"], stats["total_ms"], stats["llm_calls"], stats["tool_calls"],
        stats["retries"], stats["tokens_in"], stats["tokens_out"], stats["cost_usd"], request_id)


async def call_llm_with_retries(llm, messages, tools, cfg, budget, stats, on_delta, request_id, emit):
    max_retries = cfg["llm"]["max_retries"]
    if messages_size(messages) + tool_schema_tokens(tools) > budget.max_input_tokens:
        raise LimitReached("max_input_tokens")
    attempt = 0
    while True:
        attempt += 1
        if budget.llm_calls >= budget.max_llm_calls:
            raise LimitReached("max_llm_calls")
        if budget.time_left() <= 1:
            raise LimitReached("deadline")
        budget.llm_calls += 1
        stats["llm_calls"] += 1
        snapshot = scrub(messages)
        async with Span("llm.call", model=llm.model, prompt_version=cfg["prompt"]["version"],
                        params=llm.params(), attempt=attempt) as span:
            span.set(**{"openinference.span.kind": "LLM", "llm.model_name": llm.model,
                        "input.value": json.dumps(snapshot[-3:], ensure_ascii=False)[:8000]})
            err = None
            result = None
            started = time.perf_counter()
            first_text_ms = None

            async def track_delta(piece):
                nonlocal first_text_ms
                if piece and first_text_ms is None:
                    first_text_ms = (time.perf_counter() - started) * 1000
                await on_delta(piece)

            try:
                result = await asyncio.wait_for(llm.stream_once(messages, tools, track_delta),
                                                timeout=max(1.0, budget.time_left()))
            except asyncio.CancelledError:
                span.set(ttft_ms=first_text_ms, usage_unavailable="stream_cancelled")
                try:
                    await asyncio.shield(db.execute(
                        """INSERT INTO app.llm_calls (request_id, purpose, model, prompt_version, params, attempt,
                           status, error, ttft_ms, duration_ms, context_snapshot)
                           VALUES (%s,'agent',%s,%s,%s,%s,'cancelled','stream_cancelled',%s,%s,%s)""",
                        request_id, llm.model, cfg["prompt"]["version"], db.js(llm.params()), attempt,
                        first_text_ms, (time.perf_counter() - started) * 1000, db.js(snapshot)))
                except psycopg.Error:
                    logging.exception("cannot persist cancelled model call for %s", request_id)
                raise
            except asyncio.TimeoutError:
                err = LLMError("timeout", "request deadline reached during model call")
            except LLMError as e:
                err = e
            if result:
                usage = result["usage"]
                cost = cost_of(cfg, usage["prompt_tokens"], usage["completion_tokens"])
                stats["tokens_in"] += usage["prompt_tokens"]
                stats["tokens_out"] += usage["completion_tokens"]
                stats["cost_usd"] += cost
                span.set(**{"llm.token_count.prompt": usage["prompt_tokens"],
                            "llm.token_count.completion": usage["completion_tokens"],
                            "tokens_estimated": result["tokens_estimated"], "ttft_ms": result["ttft_ms"],
                            "cost_usd": cost, "output.value": result["content"][:4000],
                            "tool_calls": [c["function"] for c in result["tool_calls"]]})
            else:
                span.status = "error"
                span.set(error_kind=err.kind, error=err.message)
            await db.execute(
                """INSERT INTO app.llm_calls (request_id, purpose, model, prompt_version, params, attempt, status,
                   error, tokens_in, tokens_out, tokens_estimated, ttft_ms, duration_ms, cost_usd, context_snapshot)
                   VALUES (%s,'agent',%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
                request_id, llm.model, cfg["prompt"]["version"], db.js(llm.params()), attempt,
                "ok" if result else err.kind, None if result else err.message,
                result["usage"]["prompt_tokens"] if result else None,
                result["usage"]["completion_tokens"] if result else None,
                result["tokens_estimated"] if result else None,
                result["ttft_ms"] if result else None, result["duration_ms"] if result else None,
                cost_of(cfg, result["usage"]["prompt_tokens"], result["usage"]["completion_tokens"]) if result else None,
                db.js(snapshot))
        if result:
            return result

        retryable = err.kind in ("rate_limit", "server_error", "timeout") and not err.partial
        if not retryable or attempt > max_retries:
            raise err
        wait = err.retry_after if err.retry_after is not None else min(8.0, 1.5 * 2 ** (attempt - 1))
        if wait >= budget.time_left() - 1:
            raise err
        stats["retries"] += 1
        await emit("status", {"stage": "llm_retry", "attempt": attempt + 1, "reason": err.kind, "wait_s": wait})
        await asyncio.sleep(wait)


class LimitReached(Exception):
    pass


async def run_agent(identity, dialog_id, request_id, text, cfg, llm, embedder, llm_semaphore, emit):
    t0 = time.perf_counter()
    stats = {"ttft_ms": None, "total_ms": None, "llm_calls": 0, "tool_calls": 0, "retries": 0,
             "tokens_in": 0, "tokens_out": 0, "cost_usd": 0.0}
    budget = Budget(cfg)
    answer_parts = []
    status, reason = "failed", None
    proposal = None
    runner = ToolRunner(identity, request_id, dialog_id, embedder, cfg)

    async def on_delta(piece):
        if not piece:
            return
        if stats["ttft_ms"] is None:
            stats["ttft_ms"] = (time.perf_counter() - t0) * 1000
        answer_parts.append(piece)
        await emit("delta", {"text": piece})

    async with Span("agent.request", request_id=request_id, user_id=identity.user_id, dialog_id=dialog_id,
                    namespace=identity.namespace, config_version=cfg["full_version"]) as root:
        deadline = asyncio.timeout(budget.time_left())
        try:
            async with deadline:
                await db.execute(
                    "INSERT INTO app.messages (dialog_id, request_id, role, content, complete) "
                    "VALUES (%s,%s,'user',%s,false)",
                    dialog_id, request_id, text)
                async with Span("history.load") as span:
                    history = await db.fetch(
                        """SELECT role, content FROM (SELECT * FROM app.messages WHERE dialog_id=%s AND complete
                           AND request_id <> %s ORDER BY id DESC LIMIT %s) t ORDER BY id""",
                        dialog_id, request_id, cfg["budgets"]["history_messages"])
                    span.set(messages=len(history))

                query_vector = None
                await emit("status", {"stage": "memory_search_started"})
                try:
                    async with Span("query.embed"):
                        query_vector = (await embedder.embed([text]))[0]
                    facts = await memory.recall(identity, text, embedder, cfg, query_vector=query_vector)
                except (EmbeddingError, psycopg.Error) as e:
                    facts = []
                    await emit("status", {"stage": "memory_unavailable", "error": type(e).__name__})

                await emit("status", {"stage": "knowledge_search_started"})
                try:
                    found = await rag.search(text, identity, embedder, cfg, query_vector=query_vector)
                    runner.retrieved.extend(found)
                    docs = [c for c in found if c["passed_threshold"]]
                except (EmbeddingError, psycopg.Error) as e:
                    docs = []
                    await emit("status", {"stage": "knowledge_unavailable", "error": type(e).__name__})
                    root.set(knowledge_unavailable=True)

                tools = openai_tools()
                messages, used_docs, used_facts, dropped = build_messages(
                    cfg, identity, history, docs, facts, text, budget.max_input_tokens - tool_schema_tokens(tools))
                root.set(context={"documents": [f"{c['document_id']}:{c['version']}" for c in used_docs],
                                  "memory": [f["id"] for f in used_facts], "history_messages": len(messages) - 2,
                                  "dropped": dropped, "index_version": cfg["retrieval"]["index_version"]})

                final_text = ""
                while True:
                    async with llm_semaphore:
                        result = await call_llm_with_retries(llm, messages, tools, cfg, budget, stats, on_delta,
                                                             request_id, emit)
                    if not result["tool_calls"]:
                        final_text = result["content"]
                        break
                    messages.append({"role": "assistant", "content": result["content"] or None,
                                     "tool_calls": result["tool_calls"]})
                    for call in result["tool_calls"]:
                        name = call["function"]["name"]
                        raw_args = call["function"]["arguments"] or "{}"
                        key = name + raw_args
                        budget.seen_calls[key] = budget.seen_calls.get(key, 0) + 1
                        if budget.tool_calls >= budget.max_tool_calls:
                            raise LimitReached("max_tool_calls")
                        if budget.seen_calls[key] > budget.max_same:
                            raise LimitReached("repeated_tool_call")
                        budget.tool_calls += 1
                        stats["tool_calls"] += 1
                        await emit("status", {"stage": "tool_call", "tool": name})
                        try:
                            args = json.loads(raw_args)
                        except json.JSONDecodeError:
                            args = None
                        if args is None:
                            tool_status, tool_result = "rejected", {"error": "invalid_arguments",
                                                                    "message": "arguments are not valid JSON"}
                            await db.execute(
                                "INSERT INTO app.tool_calls (request_id, name, arguments, status, result) "
                                "VALUES (%s,%s,%s,'rejected',%s)", request_id, name, db.js({"raw": raw_args}),
                                db.js(tool_result))
                        else:
                            tool_status, tool_result = await runner.run(name, args)
                        if name == "create_ticket" and tool_status == "ok":
                            proposal = {**tool_result, "payload": args}
                        await emit("status", {"stage": "tool_result", "tool": name, "status": tool_status})
                        messages.append({"role": "tool", "tool_call_id": call["id"],
                                         "content": json.dumps(tool_result, ensure_ascii=False)})
                status = "completed"
                answer = "".join(answer_parts) if answer_parts else final_text
        except LLMError as e:
            status, reason = "failed", f"llm_{e.kind}"
            answer = "".join(answer_parts)
            await emit("error", {"code": reason, "message": "Модель недоступна, повторите запрос позже.",
                                 "partial": bool(answer_parts)})
        except asyncio.CancelledError:
            status, reason = "cancelled", "client_disconnected"
            answer = "".join(answer_parts)
            raise
        except Exception as e:
            if isinstance(e, LimitReached) or (isinstance(e, TimeoutError) and deadline.expired()):
                status = "limit_reached"
                reason = str(e) if isinstance(e, LimitReached) else "deadline"
                note = f"\n\n[Запрос остановлен: достигнут лимит ({reason}). Уточните вопрос или повторите позже.]"
                await on_delta(note)
            else:
                logging.exception("agent request %s failed", request_id)
                status, reason = "failed", f"internal_{type(e).__name__}"
                await emit("error", {"code": "internal_error", "message": "Внутренняя ошибка сервиса."})
            answer = "".join(answer_parts)
        finally:
            stats["total_ms"] = (time.perf_counter() - t0) * 1000
            answer = locals().get("answer", "".join(answer_parts))
            cited = find_citations(answer)
            retrieved_ids = {(c["document_id"], str(c["version"])) for c in runner.retrieved}
            unsupported = [f"{d} v{v}" for d, v in cited if (d, v) not in retrieved_ids]
            root.set(status=status, reason=reason, citations=[f"{d} v{v}" for d, v in cited],
                     unsupported_citations=unsupported, ttft_ms=stats["ttft_ms"], total_ms=stats["total_ms"],
                     llm_calls=stats["llm_calls"], tool_calls=stats["tool_calls"], cost_usd=stats["cost_usd"],
                     retrieved=[c["chunk_id"] for c in runner.retrieved])
            if status != "completed":
                root.status = "error" if status == "failed" else status
            await asyncio.shield(save_result(dialog_id, request_id, status, reason, answer, stats))
        await emit("done", {"request_id": request_id, "status": status, "reason": reason,
                            "sources": [f"{d} v{v}" for d, v in cited], "unsupported_sources": unsupported,
                            "proposal": proposal, "config_version": cfg["full_version"],
                            "ttft_ms": stats["ttft_ms"], "total_ms": stats["total_ms"],
                            "llm_calls": stats["llm_calls"], "tokens_in": stats["tokens_in"],
                            "tokens_out": stats["tokens_out"], "cost_usd": stats["cost_usd"]})
        return status


async def save_result(dialog_id, request_id, status, reason, answer, stats):
    complete = status == "completed"
    async with Span("result.commit", status=status):
        if answer:
            await db.execute(
                "INSERT INTO app.messages (dialog_id, request_id, role, content, complete) VALUES (%s,%s,'assistant',%s,%s)",
                dialog_id, request_id, answer, complete)
        await db.execute("UPDATE app.messages SET complete=%s WHERE request_id=%s AND role='user'",
                         complete, request_id)
        await finish_request(request_id, status, reason, answer, stats)
