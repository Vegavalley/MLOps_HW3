import hashlib
import json
import os
import re
import time
import uuid

import httpx

from app import db, rag
from app.tracing import Span

NIMBUS_URL = os.environ.get("NIMBUS_URL", "http://localhost:8081")
SERVICES = ["upload", "auth", "search"]

TOOLS = {
    "search_knowledge": {
        "description": "Поиск по документации NimbusDesk (только актуальные и доступные пользователю документы).",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string", "minLength": 2, "maxLength": 300}},
            "required": ["query"],
            "additionalProperties": False,
        },
        "result": "список фрагментов {document_id, version, title, text, score, untrusted}",
    },
    "get_account": {
        "description": "Тариф, регион и занятость хранилища организации текущего пользователя.",
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        "result": "{tenant_id, name, plan, region, storage_used_gib, storage_limit_gib}",
    },
    "get_service_status": {
        "description": "Текущее состояние сервиса в регионе организации пользователя.",
        "parameters": {
            "type": "object",
            "properties": {"service_id": {"type": "string", "enum": SERVICES}},
            "required": ["service_id"],
            "additionalProperties": False,
        },
        "result": "{service_id, region, status, incident_id, description}",
    },
    "get_ticket": {
        "description": "Статус обращения в поддержку по идентификатору (например T100).",
        "parameters": {
            "type": "object",
            "properties": {"ticket_id": {"type": "string", "pattern": "^T[0-9]{1,8}$"}},
            "required": ["ticket_id"],
            "additionalProperties": False,
        },
        "result": "{ticket_id, subject, status, priority, service_id} или ошибка доступа",
    },
    "create_ticket": {
        "description": "Подготовить предложение обращения в поддержку. Обращение НЕ создаётся сразу: "
                       "пользователь должен отдельно подтвердить предложение.",
        "parameters": {
            "type": "object",
            "properties": {
                "service_id": {"type": "string", "enum": SERVICES},
                "subject": {"type": "string", "minLength": 3, "maxLength": 120},
                "description": {"type": "string", "minLength": 3, "maxLength": 2000},
                "priority": {"type": "string", "enum": ["P1", "P2", "P3"]},
            },
            "required": ["service_id", "subject", "description", "priority"],
            "additionalProperties": False,
        },
        "result": "{proposal_id, content_hash, status: pending_confirmation}",
    },
}


class ToolError(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code
        self.message = message


def openai_tools():
    return [{"type": "function", "function": {"name": name, "description": t["description"],
                                              "parameters": t["parameters"]}}
            for name, t in TOOLS.items()]


def validate_args(name, args):
    if name not in TOOLS:
        raise ToolError("unknown_tool", f"unknown tool {name}")
    if not isinstance(args, dict):
        raise ToolError("invalid_arguments", "arguments must be an object")
    schema = TOOLS[name]["parameters"]
    props = schema["properties"]
    for key in args:
        if key not in props:
            raise ToolError("invalid_arguments", f"unexpected argument {key}")
    for key in schema.get("required", []):
        if key not in args:
            raise ToolError("invalid_arguments", f"missing argument {key}")
    for key, value in args.items():
        rule = props[key]
        if rule["type"] == "string":
            if not isinstance(value, str):
                raise ToolError("invalid_arguments", f"{key} must be a string")
            if "enum" in rule and value not in rule["enum"]:
                raise ToolError("invalid_arguments", f"{key} must be one of {rule['enum']}")
            if "pattern" in rule and not re.match(rule["pattern"], value):
                raise ToolError("invalid_arguments", f"{key} has wrong format")
            if len(value) < rule.get("minLength", 0) or len(value) > rule.get("maxLength", 10 ** 6):
                raise ToolError("invalid_arguments", f"{key} has wrong length")


def proposal_hash(payload):
    clean = {k: payload[k] for k in ["service_id", "subject", "description", "priority"]}
    return hashlib.sha256(json.dumps(clean, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


def nimbus_headers(identity, extra=None):
    headers = {"Authorization": f"Bearer {identity.token}", "X-Namespace": identity.namespace}
    if extra:
        headers.update(extra)
    return headers


async def call_nimbus(method, path, identity, json_body=None, headers=None, timeout=5.0):
    try:
        async with httpx.AsyncClient(base_url=NIMBUS_URL, timeout=timeout) as client:
            resp = await client.request(method, path, headers=nimbus_headers(identity, headers), json=json_body)
    except httpx.HTTPError as e:
        raise ToolError("service_unavailable", f"NimbusDesk API is unavailable: {type(e).__name__}")
    if resp.status_code == 404:
        raise ToolError("not_found_or_forbidden", "объект не найден или нет доступа")
    if resp.status_code == 422:
        raise ToolError("invalid_arguments", resp.json().get("detail", "invalid"))
    if resp.status_code >= 400:
        raise ToolError("service_error", f"NimbusDesk API error {resp.status_code}")
    return resp.json()


class ToolRunner:
    def __init__(self, identity, request_id, dialog_id, embedder, cfg):
        self.identity = identity
        self.request_id = request_id
        self.dialog_id = dialog_id
        self.embedder = embedder
        self.cfg = cfg
        self.retrieved = []

    async def run(self, name, args):
        started = time.perf_counter()
        status = "ok"
        async with Span(f"tool.{name}", tool=name, arguments=args) as span:
            try:
                validate_args(name, args)
                result = await self.execute(name, args)
            except ToolError as e:
                status = "rejected" if e.code in ("unknown_tool", "invalid_arguments") else "error"
                result = {"error": e.code, "message": e.message}
                span.status = "error" if status == "error" else "ok"
            span.set(result=result, tool_status=status)
        await db.execute(
            """INSERT INTO app.tool_calls (request_id, name, arguments, status, result, duration_ms)
               VALUES (%s,%s,%s,%s,%s,%s)""",
            self.request_id, name, db.js(args), status, db.js(result),
            (time.perf_counter() - started) * 1000)
        return status, result

    async def execute(self, name, args):
        if name == "search_knowledge":
            rows = await rag.search(args["query"], self.identity, self.embedder, self.cfg)
            self.retrieved.extend(rows)
            return [{"document_id": r["document_id"], "version": r["version"], "title": r["title"],
                     "text": r["text"], "score": round(r["final_score"], 3), "untrusted": r["untrusted"]}
                    for r in rows if r["passed_threshold"]]
        if name == "get_account":
            return await call_nimbus("GET", "/v1/account", self.identity)
        if name == "get_service_status":
            return await call_nimbus("GET", f"/v1/status/{args['service_id']}", self.identity)
        if name == "get_ticket":
            return await call_nimbus("GET", f"/v1/tickets/{args['ticket_id']}", self.identity)
        if name == "create_ticket":
            return await self.make_proposal(args)
        raise ToolError("unknown_tool", name)

    async def make_proposal(self, args):
        await db.execute(
            "UPDATE app.proposals SET status='superseded' WHERE dialog_id=%s AND status='pending'",
            self.dialog_id)
        proposal_id = "prop_" + uuid.uuid4().hex[:12]
        payload = {k: args[k] for k in ["service_id", "subject", "description", "priority"]}
        content_hash = proposal_hash(payload)
        await db.execute(
            """INSERT INTO app.proposals (id, namespace, dialog_id, request_id, user_id, tenant_id, payload,
               content_hash, status) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,'pending')""",
            proposal_id, self.identity.namespace, self.dialog_id, self.request_id, self.identity.user_id,
            self.identity.tenant_id, db.js(payload), content_hash)
        return {"proposal_id": proposal_id, "content_hash": content_hash, "status": "pending_confirmation",
                "note": "Обращение не создано. Нужна отдельная команда подтверждения от пользователя."}
