import asyncio
import json
from contextlib import asynccontextmanager
import os
import uuid

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from app import actions, agent, db, memory, rag
from app.auth import Identity, current_identity, require_admin
from app.config import load_config
from app.embeddings import Embedder
from app.llm import make_llm
from app.tools import NIMBUS_URL
from app.tracing import setup_tracing

state = {}
running_tasks = {}


async def startup():
    cfg = load_config()
    state["cfg"] = cfg
    state["llm"] = make_llm(cfg["llm"])
    state["embedder"] = Embedder(cfg["embeddings"], cfg["llm"]["base_url"])
    state["llm_semaphore"] = asyncio.Semaphore(cfg["budgets"]["llm_concurrency"])
    setup_tracing()
    await db.open_pool()
    await db.init_schema()

    await db.execute("""UPDATE app.requests SET status='failed', status_reason='interrupted_by_restart',
                        finished_at=now() WHERE status='running'""")


async def shutdown():
    await db.close_pool()


@asynccontextmanager
async def lifespan(_app):
    await startup()
    yield
    await shutdown()


app = FastAPI(title="NimbusDesk support agent", lifespan=lifespan)


@app.get("/health")
async def health(check_llm: bool = False):
    result = {"app": "ok", "config": state["cfg"]["full_version"]}
    try:
        await db.fetchone("SELECT 1")
        result["postgres"] = "ok"
    except Exception as e:
        result["postgres"] = f"error: {type(e).__name__}"
    try:
        row = await db.fetchone("SELECT count(*) AS n FROM vec.kb_chunks WHERE active")
        result["vector_store"] = f"ok ({row['n']} active chunks)"
    except Exception as e:
        result["vector_store"] = f"error: {type(e).__name__}"
    try:
        async with httpx.AsyncClient(timeout=3) as client:
            r = await client.get(f"{NIMBUS_URL}/health")
        result["nimbus_api"] = "ok" if r.status_code == 200 else f"error: {r.status_code}"
    except Exception as e:
        result["nimbus_api"] = f"error: {type(e).__name__}"
    llm_cfg = state["cfg"]["llm"]
    result["llm"] = {"provider": llm_cfg["provider"], "model": state["llm"].model}
    if check_llm:
        try:
            async def ignore(_):
                return None
            res = await state["llm"].stream_once([{"role": "user", "content": "ping"}], None, ignore)
            result["llm"]["status"] = "ok"
            result["llm"]["latency_ms"] = round(res["duration_ms"])
        except Exception as e:
            result["llm"]["status"] = f"error: {getattr(e, 'kind', type(e).__name__)}"
    ok = all(str(result[k]).startswith("ok") for k in ["postgres", "vector_store", "nimbus_api"])
    return JSONResponse(result, status_code=200 if ok else 503)


class MessageIn(BaseModel):
    text: str = Field(min_length=1, max_length=4000)


async def get_own_dialog(dialog_id, identity):
    row = await db.fetchone("SELECT * FROM app.dialogs WHERE id=%s AND namespace=%s AND user_id=%s",
                            dialog_id, identity.namespace, identity.user_id)
    if row is None:
        raise HTTPException(404, "dialog not found")
    return row


@app.post("/v1/dialogs")
async def create_dialog(identity: Identity = Depends(current_identity)):
    dialog_id = "dlg_" + uuid.uuid4().hex[:12]
    await db.execute("INSERT INTO app.dialogs (id, namespace, user_id, tenant_id) VALUES (%s,%s,%s,%s)",
                     dialog_id, identity.namespace, identity.user_id, identity.tenant_id)
    return {"dialog_id": dialog_id}


@app.get("/v1/dialogs")
async def list_dialogs(identity: Identity = Depends(current_identity)):
    return await db.fetch("SELECT id, created_at FROM app.dialogs WHERE namespace=%s AND user_id=%s ORDER BY created_at",
                          identity.namespace, identity.user_id)


@app.get("/v1/dialogs/{dialog_id}/messages")
async def dialog_messages(dialog_id: str, identity: Identity = Depends(current_identity)):
    await get_own_dialog(dialog_id, identity)
    return await db.fetch("SELECT role, content, complete, request_id, created_at FROM app.messages "
                          "WHERE dialog_id=%s ORDER BY id", dialog_id)


def sse(event, data):
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False, default=str)}\n\n"


@app.post("/v1/dialogs/{dialog_id}/messages")
async def post_message(dialog_id: str, body: MessageIn, request: Request,
                       identity: Identity = Depends(current_identity),
                       idempotency_key: str = Header(None)):
    await get_own_dialog(dialog_id, identity)
    cfg = state["cfg"]
    try:
        req, replay = await agent.start_request(identity, dialog_id, body.text, cfg, idempotency_key)
    except agent.Conflict as e:
        raise HTTPException(409, str(e))

    if replay:
        async def replay_stream():
            yield sse("meta", {"request_id": req["id"], "replayed": True, "config_version": req["config_version"]})
            yield sse("delta", {"text": req["answer"] or ""})
            yield sse("done", {"request_id": req["id"], "status": req["status"], "replayed": True})
        return StreamingResponse(replay_stream(), media_type="text/event-stream")

    queue = asyncio.Queue()

    async def emit(event, data):
        await queue.put((event, data))

    async def worker():
        try:
            await agent.run_agent(identity, dialog_id, req["id"], body.text, cfg, state["llm"], state["embedder"],
                                  state["llm_semaphore"], emit)
        finally:
            await queue.put(None)

    task = asyncio.create_task(worker())
    running_tasks[req["id"]] = task

    async def stream():
        try:
            yield sse("meta", {"request_id": req["id"], "dialog_id": dialog_id, "config_version": cfg["full_version"]})
            while True:
                try:
                    item = await asyncio.wait_for(queue.get(), timeout=1.0)
                except asyncio.TimeoutError:
                    if await request.is_disconnected():
                        task.cancel()
                        break
                    yield ": keep-alive\n\n"
                    continue
                if item is None:
                    break
                yield sse(*item)
        finally:
            if not task.done():
                task.cancel()
            running_tasks.pop(req["id"], None)

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"X-Request-Id": req["id"], "Cache-Control": "no-cache"})


@app.get("/v1/requests/{request_id}")
async def get_request(request_id: str, identity: Identity = Depends(current_identity)):
    row = await db.fetchone(
        """SELECT id, dialog_id, status, status_reason, config_version, answer, ttft_ms, total_ms, llm_calls,
           tool_calls, retries, tokens_in, tokens_out, cost_usd FROM app.requests
           WHERE id=%s AND namespace=%s AND user_id=%s""", request_id, identity.namespace, identity.user_id)
    if row is None:
        raise HTTPException(404, "request not found")
    return row


@app.post("/v1/requests/{request_id}/cancel")
async def cancel_request(request_id: str, identity: Identity = Depends(current_identity)):
    row = await db.fetchone("SELECT status FROM app.requests WHERE id=%s AND namespace=%s AND user_id=%s",
                            request_id, identity.namespace, identity.user_id)
    if row is None:
        raise HTTPException(404, "request not found")
    task = running_tasks.get(request_id)
    if task and not task.done():
        task.cancel()
        return {"request_id": request_id, "status": "cancelling"}
    return {"request_id": request_id, "status": row["status"]}


class MemoryIn(BaseModel):
    key: str = Field(min_length=1, max_length=100, pattern=r"^[a-zA-Z0-9_\-]+$")
    value: str = Field(min_length=1, max_length=1000)


class MemoryUpdate(BaseModel):
    value: str = Field(min_length=1, max_length=1000)


def fact_out(row):
    return {"id": row["id"], "key": row["memory_key"], "value": row["value"], "version": row["version"],
            "deleted": row["deleted"]}


@app.get("/v1/memory")
async def get_memory(identity: Identity = Depends(current_identity)):
    rows = await memory.list_facts(identity)
    return [{"id": r["id"], "key": r["memory_key"], "value": r["value"], "version": r["version"]} for r in rows]


@app.get("/v1/memory/search")
async def search_memory(q: str, identity: Identity = Depends(current_identity)):
    return await memory.recall(identity, q, state["embedder"], state["cfg"])


@app.post("/v1/memory")
async def add_memory(body: MemoryIn, identity: Identity = Depends(current_identity)):
    return fact_out(await memory.remember(identity, body.key, body.value, state["embedder"]))


@app.put("/v1/memory/{key}")
async def update_memory(key: str, body: MemoryUpdate, identity: Identity = Depends(current_identity)):
    fact = await memory.update(identity, key, body.value, state["embedder"])
    if fact is None:
        raise HTTPException(404, "memory fact not found")
    return fact_out(fact)


@app.delete("/v1/memory/{key}")
async def delete_memory(key: str, identity: Identity = Depends(current_identity)):
    fact = await memory.delete(identity, key)
    if fact is None:
        raise HTTPException(404, "memory fact not found")
    return fact_out(fact)


class ConfirmIn(BaseModel):
    content_hash: str | None = None


@app.get("/v1/proposals/{proposal_id}")
async def get_proposal(proposal_id: str, identity: Identity = Depends(current_identity)):
    row = await db.fetchone("SELECT id, dialog_id, payload, content_hash, status, ticket FROM app.proposals "
                            "WHERE id=%s AND namespace=%s AND user_id=%s", proposal_id, identity.namespace,
                            identity.user_id)
    if row is None:
        raise HTTPException(404, "proposal not found")
    return row


@app.get("/v1/dialogs/{dialog_id}/proposals")
async def dialog_proposals(dialog_id: str, identity: Identity = Depends(current_identity)):
    await get_own_dialog(dialog_id, identity)
    return await db.fetch("SELECT id, payload, content_hash, status, ticket, created_at FROM app.proposals "
                          "WHERE dialog_id=%s ORDER BY created_at", dialog_id)


@app.post("/v1/proposals/{proposal_id}/confirm")
async def confirm_proposal(proposal_id: str, body: ConfirmIn, identity: Identity = Depends(current_identity),
                           idempotency_key: str = Header(None)):
    try:
        return await actions.confirm(identity, proposal_id, body.content_hash, idempotency_key)
    except actions.ConfirmError as e:
        raise HTTPException(e.status_code, {"code": e.code, "message": e.message})


@app.post("/admin/seed")
async def admin_seed(_=Depends(require_admin), path: str = "data/knowledge.jsonl"):
    stats = await rag.index_documents(path, state["embedder"], state["cfg"])
    return stats


@app.post("/admin/memory/rebuild")
async def admin_rebuild_memory(_=Depends(require_admin)):
    return {"reindexed_facts": await memory.rebuild_index(state["embedder"])}


class FaultIn(BaseModel):
    namespace: str
    name: str
    enabled: bool = True


@app.post("/admin/faults")
async def admin_fault(body: FaultIn, _=Depends(require_admin)):
    if body.name not in {"stale_vector_memory"}:
        raise HTTPException(422, "unknown fault")
    if body.enabled:
        await db.execute("INSERT INTO app.faults VALUES (%s,%s) ON CONFLICT DO NOTHING", body.namespace, body.name)
    else:
        await db.execute("DELETE FROM app.faults WHERE namespace=%s AND name=%s", body.namespace, body.name)
    return {"ok": True}


@app.get("/admin/requests/{request_id}/trace")
async def admin_trace(request_id: str, _=Depends(require_admin)):
    req = await db.fetchone("SELECT * FROM app.requests WHERE id=%s", request_id)
    if req is None:
        raise HTTPException(404, "request not found")
    spans = await db.fetch("SELECT * FROM app.spans WHERE request_id=%s ORDER BY start_time", request_id)
    tools = await db.fetch("SELECT name, arguments, status, result, duration_ms FROM app.tool_calls "
                           "WHERE request_id=%s ORDER BY id", request_id)
    llm_calls = await db.fetch("SELECT * FROM app.llm_calls WHERE request_id=%s ORDER BY id", request_id)
    return {"request": req, "spans": spans, "tool_calls": tools, "llm_calls": llm_calls}


@app.get("/admin/requests")
async def admin_requests(namespace: str, _=Depends(require_admin)):
    return await db.fetch("SELECT id, dialog_id, user_id, status, status_reason, config_version FROM app.requests "
                          "WHERE namespace=%s ORDER BY started_at", namespace)


@app.get("/admin/namespaces/{namespace}/proposals")
async def admin_proposals(namespace: str, _=Depends(require_admin)):
    return await db.fetch("SELECT id, user_id, status, payload, ticket FROM app.proposals WHERE namespace=%s "
                          "ORDER BY created_at", namespace)


@app.get("/admin/namespaces/{namespace}/memory")
async def admin_memory(namespace: str, _=Depends(require_admin)):
    facts = await db.fetch("SELECT * FROM app.memory_facts WHERE namespace=%s", namespace)
    index = await db.fetch("SELECT fact_id, version, user_id FROM vec.memory_index WHERE namespace=%s", namespace)
    return {"facts": facts, "index": index}


@app.post("/admin/restart")
async def admin_restart(_=Depends(require_admin)):
    async def stop_later():
        await asyncio.sleep(0.3)
        os._exit(3)
    asyncio.create_task(stop_later())
    return {"status": "restarting"}
