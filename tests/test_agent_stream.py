import asyncio
import json
import os

import httpx
import pytest

from conftest import TOKENS, ask, client, headers, new_dialog, new_namespace, run
from app.llm import LLMClient, LLMError


def test_stream_events_and_history():
    ns = new_namespace("stream")

    async def body():
        from app import db
        async with client() as c:
            d = await new_dialog(c, "alice", ns)
            r, events = await ask(c, "alice", ns, d, "Какой у моей организации сейчас тариф?")
            kinds = [e for e, _ in events]
            assert kinds[0] == "meta" and kinds[-1] == "done"

            assert kinds.index("status") < kinds.index("delta")
            done = events[-1][1]
            assert done["status"] == "completed" and done["ttft_ms"] > 0
            req = await db.fetchone("SELECT * FROM app.requests WHERE id=%s", done["request_id"])
            assert req["config_version"].startswith("baseline@")
            tools = await db.fetch("SELECT name FROM app.tool_calls WHERE request_id=%s", done["request_id"])
            assert [t["name"] for t in tools] == ["get_account"]
            msgs = (await c.get(f"/v1/dialogs/{d}/messages", headers=headers("alice", ns))).json()
            assert [m["role"] for m in msgs] == ["user", "assistant"] and all(m["complete"] for m in msgs)

            r = await c.get(f"/v1/dialogs/{d}/messages", headers=headers("anton", ns))
            assert r.status_code == 404
            spans = await db.fetch("SELECT name, trace_id FROM app.spans WHERE request_id=%s", done["request_id"])
            names = {s["name"] for s in spans}
            assert {"agent.request", "history.load", "memory.recall", "retrieval.search", "llm.call",
                    "tool.get_account", "result.commit"} <= names
            assert len({s["trace_id"] for s in spans}) == 1
            dump = json.dumps(await db.fetch("SELECT attributes FROM app.spans"), default=str)
            assert all(t not in dump for t in TOKENS.values())

    run(body)


def test_no_unneeded_tools_for_plain_question():
    ns = new_namespace("plain")

    async def body():
        from app import db
        async with client() as c:
            d = await new_dialog(c, "alice", ns)
            r, events = await ask(c, "alice", ns, d, "Сколько дней хранится корзина?")
            done = events[-1][1]
            tools = await db.fetch("SELECT name FROM app.tool_calls WHERE request_id=%s", done["request_id"])
            assert tools == []

    run(body)


@pytest.mark.parametrize("fail_first", [False, True])
def test_query_embedding_is_shared_or_retried(monkeypatch, fail_first):
    ns = new_namespace("query-embed")
    question = "Сколько дней хранится корзина?"

    async def body():
        from app import main
        from app.embeddings import EmbeddingError

        embedder = main.state["embedder"]
        embed = embedder.embed
        calls = []

        async def track_embed(texts, kind="query"):
            calls.append(texts)
            if fail_first and len(calls) == 1:
                raise EmbeddingError("temporary failure")
            return await embed(texts, kind=kind)

        monkeypatch.setattr(embedder, "embed", track_embed)
        async with client() as c:
            dialog = await new_dialog(c, "alice", ns)
            _, events = await ask(c, "alice", ns, dialog, question)

        stages = [data.get("stage") for event, data in events if event == "status"]
        assert events[-1][1]["status"] == "completed"
        assert calls == [[question]] * (2 if fail_first else 1)
        assert ("memory_unavailable" in stages) == fail_first
        assert "knowledge_unavailable" not in stages

    run(body)


def test_second_request_in_same_dialog_conflicts():
    ns = new_namespace("busy")

    async def body():
        from app import db
        async with client() as c:
            d = await new_dialog(c, "alice", ns)
            await db.execute("""INSERT INTO app.requests (id, dialog_id, namespace, user_id, status, config_name,
                                config_version, user_text) VALUES ('req_busy', %s, %s, 'alice', 'running', 'x', 'x', 'x')""",
                             d, ns)
            r, _ = await ask(c, "alice", ns, d, "Привет")
            assert r.status_code == 409

            d2 = await new_dialog(c, "alice", ns)
            r, _ = await ask(c, "alice", ns, d2, "Привет")
            assert r.status_code == 200

    run(body)


def test_request_idempotency_key_replay_and_conflict():
    ns = new_namespace("ridem")

    async def body():
        from app import db
        async with client() as c:
            d = await new_dialog(c, "alice", ns)
            r1, ev1 = await ask(c, "alice", ns, d, "Сколько дней хранится корзина?", {"Idempotency-Key": "q1"})
            r2, ev2 = await ask(c, "alice", ns, d, "Сколько дней хранится корзина?", {"Idempotency-Key": "q1"})
            assert ev2[-1][1]["replayed"] is True
            assert ev2[-1][1]["request_id"] == ev1[-1][1]["request_id"]
            calls = await db.fetchone("SELECT count(*) AS n FROM app.llm_calls l JOIN app.requests r ON r.id=l.request_id "
                                      "WHERE r.dialog_id=%s", d)
            assert calls["n"] == 1
            r3, _ = await ask(c, "alice", ns, d, "Другой вопрос", {"Idempotency-Key": "q1"})
            assert r3.status_code == 409

    run(body)


def test_loop_limit(monkeypatch):
    monkeypatch.setenv("FAKE_LLM_LOOP", "1")
    ns = new_namespace("loop")

    async def body():
        async with client() as c:
            d = await new_dialog(c, "alice", ns)
            r, events = await ask(c, "alice", ns, d, "Какой тариф?")
            done = events[-1][1]
            assert done["status"] == "limit_reached"
            assert done["reason"] in ("repeated_tool_call", "max_llm_calls", "max_tool_calls")
            response = await c.get(f"/v1/dialogs/{d}/messages", headers=headers("alice", ns))
            assert response.status_code == 200
            messages = response.json()
            assert [message["role"] for message in messages] == ["user", "assistant"]
            assert all(not message["complete"] for message in messages)

    run(body)


@pytest.mark.parametrize("stage", ["search", "queue", "tool"])
def test_request_deadline_stops_work(monkeypatch, stage):
    ns = new_namespace("deadline")

    async def body():
        from app import agent, main

        interrupted = asyncio.Event()

        async def blocked(*args, **kwargs):
            try:
                await asyncio.Future()
            finally:
                interrupted.set()

        async with client() as c:
            d = await new_dialog(c, "alice", ns)
            monkeypatch.setitem(main.state["cfg"]["budgets"], "request_deadline_s", 3)
            if stage == "search":
                monkeypatch.setattr(agent.rag, "search", blocked)
            elif stage == "queue":
                monkeypatch.setattr(main.state["llm_semaphore"], "acquire", blocked)
            else:
                monkeypatch.setattr(agent.ToolRunner, "run", blocked)

            response, events = await asyncio.wait_for(
                ask(c, "alice", ns, d, "Какой у моей организации сейчас тариф?"), timeout=8
            )
            assert response.status_code == 200
            assert events[-1][0] == "done"
            done = events[-1][1]
            assert done["status"] == "limit_reached" and done["reason"] == "deadline"
            assert interrupted.is_set()
            assert done["llm_calls"] == (1 if stage == "tool" else 0)

    run(body)


def test_tool_result_cannot_exceed_next_model_call_budget(monkeypatch):
    ns = new_namespace("tool-budget")

    async def body():
        from app import agent

        async def oversized_result(*args):
            return "ok", {"data": "a" * 30_000}

        monkeypatch.setattr(agent.ToolRunner, "run", oversized_result)
        async with client() as c:
            d = await new_dialog(c, "alice", ns)
            response, events = await ask(c, "alice", ns, d, "Какой у моей организации сейчас тариф?")
            assert response.status_code == 200
            done = events[-1][1]
            assert done["status"] == "limit_reached" and done["reason"] == "max_input_tokens"
            assert done["llm_calls"] == 1

    run(body)


def test_llm_failure_is_reported(monkeypatch):
    monkeypatch.setenv("FAKE_LLM_FAULT", "rate_limit")
    ns = new_namespace("llmerr")

    async def body():
        from app import db
        async with client() as c:
            d = await new_dialog(c, "alice", ns)
            r, events = await ask(c, "alice", ns, d, "Сколько дней хранится корзина?")
            kinds = [e for e, _ in events]
            assert "error" in kinds and "delta" not in kinds
            done = events[-1][1]
            assert done["status"] == "failed" and done["reason"] == "llm_rate_limit"
            req = await db.fetchone("SELECT retries, llm_calls FROM app.requests WHERE id=%s", done["request_id"])
            assert req["retries"] == 2 and req["llm_calls"] == 3
            msgs = (await c.get(f"/v1/dialogs/{d}/messages", headers=headers("alice", ns))).json()
            assert all(not m["complete"] for m in msgs)

    run(body)


def test_vector_store_down_degrades(monkeypatch):
    monkeypatch.setenv("FAULT_VECTOR_DOWN", "1")
    ns = new_namespace("vdown")

    async def body():
        async with client() as c:
            d = await new_dialog(c, "alice", ns)
            r, events = await ask(c, "alice", ns, d, "Сколько дней хранится корзина?")
            stages = [x.get("stage") for e, x in events if e == "status"]
            assert "knowledge_unavailable" in stages and "memory_unavailable" in stages
            assert events[-1][1]["status"] == "completed"

    run(body)


def test_cancel_marks_request_and_keeps_partial_out_of_history(monkeypatch):
    monkeypatch.setenv("FAKE_LLM_DELAY", "0.2")
    ns = new_namespace("cancel")

    async def body():
        from app import agent, db, main
        from app.auth import USERS, Identity
        me = Identity("alice", "aurora", "user", TOKENS["alice"], ns)
        await db.execute("INSERT INTO app.dialogs (id, namespace, user_id, tenant_id) VALUES ('dlg_c_' || %s, %s, 'alice', 'aurora')", ns, ns)
        d = "dlg_c_" + ns
        req, _ = await agent.start_request(me, d, "Сколько дней хранится корзина?", main.state["cfg"])
        got = []

        async def emit(e, data):
            got.append(e)

        task = asyncio.create_task(agent.run_agent(me, d, req["id"], "Сколько дней хранится корзина?",
                                                   main.state["cfg"], main.state["llm"], main.state["embedder"],
                                                   main.state["llm_semaphore"], emit))
        while "delta" not in got:
            await asyncio.sleep(0.05)
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        row = await db.fetchone("SELECT status, status_reason FROM app.requests WHERE id=%s", req["id"])
        assert row["status"] == "cancelled"
        llm_call = await db.fetchone(
            "SELECT status, ttft_ms, tokens_in, cost_usd FROM app.llm_calls WHERE request_id=%s", req["id"])
        assert llm_call["status"] == "cancelled" and llm_call["ttft_ms"] > 0
        assert llm_call["tokens_in"] is None and llm_call["cost_usd"] is None
        msgs = await db.fetch("SELECT role, complete FROM app.messages WHERE dialog_id=%s", d)
        assert all(not m["complete"] for m in msgs)

        req2, _ = await agent.start_request(me, d, "ещё вопрос", main.state["cfg"])
        assert req2["status"] == "running"

    run(body)


def test_llm_client_retries_and_errors():
    cfg = {"model": "m", "base_url": "http://llm", "temperature": 0, "top_p": 1, "max_output_tokens": 50,
           "call_timeout_s": 2}
    ok_body = ('data: {"choices":[{"delta":{"content":"Привет"}}]}\n\n'
               'data: {"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":5,"completion_tokens":1}}\n\n'
               'data: [DONE]\n\n')

    def handler(status, body="", headers=None):
        return lambda request: httpx.Response(status, text=body, headers=headers or {})

    async def collect(c):
        parts = []

        async def on_delta(t):
            parts.append(t)
        res = await c.stream_once([{"role": "user", "content": "x"}], None, on_delta)
        return res, parts

    async def body():
        res, parts = await collect(LLMClient(cfg, transport=httpx.MockTransport(handler(200, ok_body))))
        assert parts == ["Привет"] and res["usage"]["prompt_tokens"] == 5 and not res["tokens_estimated"]
        for status, kind in [(429, "rate_limit"), (503, "server_error"), (400, "client_error")]:
            try:
                await collect(LLMClient(cfg, transport=httpx.MockTransport(handler(status, "err", {"retry-after": "3"}))))
                assert False
            except LLMError as e:
                assert e.kind == kind
                if status == 429:
                    assert e.retry_after == 3

        def timeout_handler(request):
            raise httpx.ReadTimeout("slow")
        try:
            await collect(LLMClient(cfg, transport=httpx.MockTransport(timeout_handler)))
            assert False
        except LLMError as e:
            assert e.kind == "timeout"
        broken = 'data: {"choices":[{"delta":{"content":"Нач"}}]}\n\ndata: {broken\n\n'
        try:
            await collect(LLMClient(cfg, transport=httpx.MockTransport(handler(200, broken))))
            assert False
        except LLMError as e:
            assert e.partial is True

        for retry_after, expected in [("invalid", None), ("0", 0), ("Wed, 21 Oct 2015 07:28:00 GMT", 0)]:
            transport = httpx.MockTransport(handler(429, "err", {"retry-after": retry_after}))
            with pytest.raises(LLMError) as caught:
                await collect(LLMClient(cfg, transport=transport))
            assert caught.value.kind == "rate_limit"
            assert caught.value.retry_after == expected

        partial_text = 'data: {"choices":[{"delta":{"content":"Нач"}}]}\n\n'
        for stream, partial in [("", False), (partial_text, True)]:
            with pytest.raises(LLMError, match="ended before completion") as caught:
                await collect(LLMClient(cfg, transport=httpx.MockTransport(handler(200, stream))))
            assert caught.value.kind == "server_error"
            assert caught.value.partial is partial

        for end in ['data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n', 'data: [DONE]\n\n']:
            res, parts = await collect(LLMClient(cfg, transport=httpx.MockTransport(handler(200, partial_text + end))))
            assert res["content"] == "Нач" and parts == ["Нач"]

    asyncio.run(body())
