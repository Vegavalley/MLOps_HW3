import asyncio
import os
import socket
import sys
import tempfile
import threading
import time

import psycopg

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


NIMBUS_PORT = free_port()
MAIN_DB = os.environ.get("DATABASE_URL", "postgresql://nimbus:nimbus@localhost:5432/agent")
TEST_DB = os.environ.get("TEST_DATABASE_URL", MAIN_DB.rsplit("/", 1)[0] + "/agent_test")

TOKENS = {"alice": "tok_testalice0001", "anton": "tok_testanton0001", "olga": "tok_testolga00001",
          "boris": "tok_testboris0001"}
os.environ.update({
    "DATABASE_URL": TEST_DB,
    "LLM_PROVIDER": "fake",
    "EMBEDDINGS_PROVIDER": "hash",
    "LLM_API_KEY": "",
    "USER_TOKENS": ",".join(f"{u}={t}" for u, t in TOKENS.items()),
    "ADMIN_TOKEN": "adm_test_admin_token",
    "NIMBUS_ADMIN_TOKEN": "adm_test_admin_token",
    "ALLOW_TEST_NAMESPACES": "1",
    "NIMBUS_URL": f"http://127.0.0.1:{NIMBUS_PORT}",
    "NIMBUS_DB": os.path.join(tempfile.mkdtemp(), "nimbus_test.sqlite3"),
    "NIMBUS_STATE_FILE": "data/service_state.json",
    "AGENT_CONFIG": "baseline",
})
os.environ.pop("OTEL_EXPORTER_OTLP_ENDPOINT", None)
for var in ["HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy"]:
    os.environ.pop(var, None)


def create_test_database():
    admin = psycopg.connect(TEST_DB.rsplit("/", 1)[0] + "/postgres", autocommit=True)
    exists = admin.execute("SELECT 1 FROM pg_database WHERE datname = 'agent_test'").fetchone()
    if not exists:
        admin.execute("CREATE DATABASE agent_test")
    admin.close()
    conn = psycopg.connect(TEST_DB, autocommit=True)
    conn.execute("DROP SCHEMA IF EXISTS app CASCADE")
    conn.execute("DROP SCHEMA IF EXISTS vec CASCADE")
    conn.close()


def start_nimbus():
    import uvicorn
    from nimbus.main import asgi_app
    server = uvicorn.Server(uvicorn.Config(asgi_app, host="127.0.0.1", port=NIMBUS_PORT, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    for _ in range(100):
        try:
            socket.create_connection(("127.0.0.1", NIMBUS_PORT), timeout=0.2).close()
            return
        except OSError:
            time.sleep(0.05)
    raise RuntimeError("nimbus did not start")


create_test_database()
start_nimbus()


def run(coro_fn):
    from app import db, main, rag

    async def wrapper():
        await main.startup()
        if not await db.fetchone("SELECT 1 FROM vec.kb_chunks LIMIT 1"):
            await rag.index_documents("data/knowledge.jsonl", main.state["embedder"], main.state["cfg"])
        try:
            return await coro_fn()
        finally:
            await db.close_pool()

    return asyncio.run(wrapper())


def headers(user, namespace=None):
    h = {"Authorization": f"Bearer {TOKENS[user]}"}
    if namespace:
        h["X-Namespace"] = namespace
        h["X-Admin-Token"] = os.environ["ADMIN_TOKEN"]
    return h


def new_namespace(prefix="t"):
    import uuid

    import httpx
    ns = f"{prefix}-{uuid.uuid4().hex[:8]}"
    httpx.post(f"{os.environ['NIMBUS_URL']}/admin/namespaces/{ns}/reset",
               headers={"X-Admin-Token": os.environ["ADMIN_TOKEN"]})
    return ns


def client():
    import httpx

    from app.main import app
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test", timeout=30)


def parse_sse(text):
    import json
    events = []
    event = None
    for line in text.splitlines():
        if line.startswith("event:"):
            event = line[6:].strip()
        elif line.startswith("data:"):
            events.append((event, json.loads(line[5:])))
    return events


async def ask(c, user, ns, dialog_id, text, extra_headers=None):
    h = headers(user, ns)
    if extra_headers:
        h.update(extra_headers)
    r = await c.post(f"/v1/dialogs/{dialog_id}/messages", json={"text": text}, headers=h)
    return r, parse_sse(r.text) if r.status_code == 200 else []


async def new_dialog(c, user, ns):
    r = await c.post("/v1/dialogs", headers=headers(user, ns))
    return r.json()["dialog_id"]
