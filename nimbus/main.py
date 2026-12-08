import hashlib
import json
import os
import sqlite3
import threading

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse

STATE_FILE = os.environ.get("NIMBUS_STATE_FILE", "data/service_state.json")
DB_FILE = os.environ.get("NIMBUS_DB", "nimbus.sqlite3")
ADMIN_TOKEN = os.environ.get("NIMBUS_ADMIN_TOKEN", "")
VALID_SERVICES = {"upload", "auth", "search"}

app = FastAPI(title="NimbusDesk domain API")
db_lock = threading.Lock()


def load_tokens():
    tokens = {}
    raw = os.environ.get("USER_TOKENS", "")
    for pair in raw.split(","):
        if "=" in pair:
            user, token = pair.split("=", 1)
            tokens[token.strip()] = user.strip()
    return tokens


TOKENS = load_tokens()


def connect():
    conn = sqlite3.connect(DB_FILE, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


conn = connect()


def init_db():
    with db_lock:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS namespaces (ns TEXT PRIMARY KEY, next_ticket INTEGER NOT NULL);
            CREATE TABLE IF NOT EXISTS identities (ns TEXT, user_id TEXT, tenant_id TEXT, role TEXT,
                PRIMARY KEY (ns, user_id));
            CREATE TABLE IF NOT EXISTS accounts (ns TEXT, tenant_id TEXT, data TEXT,
                PRIMARY KEY (ns, tenant_id));
            CREATE TABLE IF NOT EXISTS statuses (ns TEXT, service_id TEXT, region TEXT, data TEXT,
                PRIMARY KEY (ns, service_id, region));
            CREATE TABLE IF NOT EXISTS tickets (ns TEXT, ticket_id TEXT, user_id TEXT, tenant_id TEXT,
                data TEXT, PRIMARY KEY (ns, ticket_id));
            CREATE TABLE IF NOT EXISTS idempotency (ns TEXT, user_id TEXT, key TEXT, body_hash TEXT,
                ticket_id TEXT, PRIMARY KEY (ns, user_id, key));
            CREATE TABLE IF NOT EXISTS faults (ns TEXT, name TEXT, PRIMARY KEY (ns, name));
            """
        )
        conn.commit()


def seed_namespace(ns, reset=False):
    state = json.load(open(STATE_FILE, encoding="utf-8"))
    with db_lock:
        if reset:
            for table in ["identities", "accounts", "statuses", "tickets", "idempotency", "faults", "namespaces"]:
                conn.execute(f"DELETE FROM {table} WHERE ns = ?", (ns,))
        conn.execute("INSERT OR IGNORE INTO namespaces (ns, next_ticket) VALUES (?, 1000)", (ns,))
        for ident in state["identities"]:
            conn.execute(
                "INSERT OR REPLACE INTO identities VALUES (?, ?, ?, ?)",
                (ns, ident["user_id"], ident["tenant_id"], ident["role"]),
            )
        for acc in state["accounts"]:
            conn.execute(
                "INSERT OR REPLACE INTO accounts VALUES (?, ?, ?)",
                (ns, acc["tenant_id"], json.dumps(acc, ensure_ascii=False)),
            )
        for st in state["service_statuses"]:
            conn.execute(
                "INSERT OR REPLACE INTO statuses VALUES (?, ?, ?, ?)",
                (ns, st["service_id"], st["region"], json.dumps(st, ensure_ascii=False)),
            )
        for t in state["tickets"]:
            conn.execute(
                "INSERT OR IGNORE INTO tickets VALUES (?, ?, ?, ?, ?)",
                (ns, t["ticket_id"], t["user_id"], t["tenant_id"], json.dumps(t, ensure_ascii=False)),
            )
        conn.commit()


init_db()
if os.environ.get("NIMBUS_AUTO_SEED", "1") == "1":
    seed_namespace("main")


def get_identity(authorization, ns):
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(401, "missing token")
    user_id = TOKENS.get(authorization[7:].strip())
    if not user_id:
        raise HTTPException(401, "invalid token")
    with db_lock:
        row = conn.execute("SELECT * FROM identities WHERE ns = ? AND user_id = ?", (ns, user_id)).fetchone()
    if not row:
        raise HTTPException(404, "namespace not seeded")
    return dict(row)


def check_admin(token):
    if not ADMIN_TOKEN or token != ADMIN_TOKEN:
        raise HTTPException(403, "admin only")


@app.get("/health")
def health():
    with db_lock:
        conn.execute("SELECT 1").fetchone()
    return {"status": "ok"}


@app.get("/v1/account")
def get_account(authorization: str = Header(None), x_namespace: str = Header("main")):
    me = get_identity(authorization, x_namespace)
    with db_lock:
        row = conn.execute(
            "SELECT data FROM accounts WHERE ns = ? AND tenant_id = ?", (x_namespace, me["tenant_id"])
        ).fetchone()
    return json.loads(row["data"])


@app.get("/v1/status/{service_id}")
def get_status(service_id: str, authorization: str = Header(None), x_namespace: str = Header("main")):
    me = get_identity(authorization, x_namespace)
    if service_id not in VALID_SERVICES:
        raise HTTPException(422, f"unknown service_id, allowed: {sorted(VALID_SERVICES)}")
    with db_lock:
        acc = json.loads(
            conn.execute(
                "SELECT data FROM accounts WHERE ns = ? AND tenant_id = ?", (x_namespace, me["tenant_id"])
            ).fetchone()["data"]
        )
        row = conn.execute(
            "SELECT data FROM statuses WHERE ns = ? AND service_id = ? AND region = ?",
            (x_namespace, service_id, acc["region"]),
        ).fetchone()
    if not row:
        raise HTTPException(404, "status not found")
    return json.loads(row["data"])


def can_read(me, ticket_row):
    if ticket_row["tenant_id"] != me["tenant_id"]:
        return False
    if me["role"] == "operator":
        return True
    return ticket_row["user_id"] == me["user_id"]


@app.get("/v1/tickets/{ticket_id}")
def get_ticket(ticket_id: str, authorization: str = Header(None), x_namespace: str = Header("main")):
    me = get_identity(authorization, x_namespace)
    with db_lock:
        row = conn.execute(
            "SELECT * FROM tickets WHERE ns = ? AND ticket_id = ?", (x_namespace, ticket_id)
        ).fetchone()

    if not row or not can_read(me, row):
        raise HTTPException(404, "ticket not found or access denied")
    return json.loads(row["data"])


@app.get("/v1/tickets")
def list_tickets(authorization: str = Header(None), x_namespace: str = Header("main")):
    me = get_identity(authorization, x_namespace)
    with db_lock:
        rows = conn.execute("SELECT * FROM tickets WHERE ns = ?", (x_namespace,)).fetchall()
    return [json.loads(r["data"]) for r in rows if can_read(me, r)]


@app.post("/v1/tickets")
async def create_ticket(
    request: Request,
    authorization: str = Header(None),
    x_namespace: str = Header("main"),
    idempotency_key: str = Header(None),
):
    me = get_identity(authorization, x_namespace)
    if not idempotency_key:
        raise HTTPException(400, "Idempotency-Key header is required")
    body = await request.json()
    for field in ["service_id", "subject", "description", "priority"]:
        if not isinstance(body.get(field), str) or not body[field].strip():
            raise HTTPException(422, f"field {field} is required")
    if body["service_id"] not in VALID_SERVICES:
        raise HTTPException(422, "unknown service_id")
    if body["priority"] not in {"P1", "P2", "P3"}:
        raise HTTPException(422, "priority must be P1, P2 or P3")
    clean = {k: body[k] for k in ["service_id", "subject", "description", "priority"]}
    body_hash = hashlib.sha256(json.dumps(clean, sort_keys=True, ensure_ascii=False).encode()).hexdigest()

    with db_lock:
        old = conn.execute(
            "SELECT * FROM idempotency WHERE ns = ? AND user_id = ? AND key = ?",
            (x_namespace, me["user_id"], idempotency_key),
        ).fetchone()
        if old:
            if old["body_hash"] != body_hash:
                raise HTTPException(409, "Idempotency-Key was used with another request body")
            row = conn.execute(
                "SELECT data FROM tickets WHERE ns = ? AND ticket_id = ?", (x_namespace, old["ticket_id"])
            ).fetchone()
            return JSONResponse(json.loads(row["data"]), status_code=200, headers={"Idempotent-Replay": "true"})

        num = conn.execute("SELECT next_ticket FROM namespaces WHERE ns = ?", (x_namespace,)).fetchone()[0]
        ticket_id = f"T{num}"
        ticket = {"ticket_id": ticket_id, "user_id": me["user_id"], "tenant_id": me["tenant_id"], **clean,
                  "status": "open"}
        conn.execute("UPDATE namespaces SET next_ticket = next_ticket + 1 WHERE ns = ?", (x_namespace,))
        conn.execute(
            "INSERT INTO tickets VALUES (?, ?, ?, ?, ?)",
            (x_namespace, ticket_id, me["user_id"], me["tenant_id"], json.dumps(ticket, ensure_ascii=False)),
        )
        conn.execute(
            "INSERT INTO idempotency VALUES (?, ?, ?, ?, ?)",
            (x_namespace, me["user_id"], idempotency_key, body_hash, ticket_id),
        )
        fault = conn.execute(
            "SELECT 1 FROM faults WHERE ns = ? AND name = 'lost_write_response_once'", (x_namespace,)
        ).fetchone()
        if fault:
            conn.execute("DELETE FROM faults WHERE ns = ? AND name = 'lost_write_response_once'", (x_namespace,))
        conn.commit()

    if fault:
        request.state.drop_connection = True
    return JSONResponse(ticket, status_code=201)


@app.post("/admin/namespaces/{ns}/reset")
def admin_reset(ns: str, x_admin_token: str = Header(None)):
    check_admin(x_admin_token)
    seed_namespace(ns, reset=True)
    return {"namespace": ns, "status": "reset"}


@app.post("/admin/seed")
def admin_seed(x_admin_token: str = Header(None)):
    check_admin(x_admin_token)
    seed_namespace("main")
    return {"namespace": "main", "status": "seeded"}


@app.post("/admin/namespaces/{ns}/faults/{name}")
def admin_fault(ns: str, name: str, x_admin_token: str = Header(None)):
    check_admin(x_admin_token)
    if name not in {"lost_write_response_once"}:
        raise HTTPException(422, "unknown fault")
    with db_lock:
        conn.execute("INSERT OR IGNORE INTO faults VALUES (?, ?)", (ns, name))
        conn.commit()
    return {"namespace": ns, "fault": name}


@app.get("/admin/namespaces/{ns}/tickets")
def admin_tickets(ns: str, x_admin_token: str = Header(None)):
    check_admin(x_admin_token)
    with db_lock:
        rows = conn.execute("SELECT data FROM tickets WHERE ns = ? ORDER BY ticket_id", (ns,)).fetchall()
    return [json.loads(r["data"]) for r in rows]


class DropConnection:
    def __init__(self, inner):
        self.inner = inner

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.inner(scope, receive, send)
        scope.setdefault("state", {})

        async def guarded_send(message):
            if scope["state"].get("drop_connection") and message["type"] == "http.response.start":
                headers = [(k, v) for k, v in message.get("headers", []) if k.lower() != b"content-length"]
                headers.append((b"content-length", b"100000"))
                await send({**message, "headers": headers})
                await send({"type": "http.response.body", "body": b"{", "more_body": True})
                raise ConnectionAbortedError("simulated lost response")
            await send(message)

        await self.inner(scope, receive, guarded_send)


asgi_app = DropConnection(app)
