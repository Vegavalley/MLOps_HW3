import pytest

from conftest import headers, new_namespace, run
from app.auth import Identity
from app.tools import ToolError, ToolRunner, validate_args
from conftest import TOKENS


def ident(user, ns):
    from app.auth import USERS
    u = USERS[user]
    return Identity(user, u["tenant_id"], u["role"], TOKENS[user], ns)


def test_unknown_tool_and_bad_schema():
    with pytest.raises(ToolError) as e:
        validate_args("drop_database", {})
    assert e.value.code == "unknown_tool"
    with pytest.raises(ToolError) as e:
        validate_args("get_service_status", {"service_id": "billing"})
    assert e.value.code == "invalid_arguments"
    with pytest.raises(ToolError):
        validate_args("get_ticket", {"ticket_id": "T1; DROP TABLE"})
    with pytest.raises(ToolError):
        validate_args("get_ticket", {})

    with pytest.raises(ToolError):
        validate_args("get_account", {"tenant_id": "borealis"})
    validate_args("get_ticket", {"ticket_id": "T100"})


def test_ticket_access_rules():
    ns = new_namespace("access")

    async def body():
        from app import main
        cfg = main.state["cfg"]
        emb = main.state["embedder"]
        alice = ToolRunner(ident("alice", ns), "req_test", "dlg_test", emb, cfg)
        olga = ToolRunner(ident("olga", ns), "req_test", "dlg_test", emb, cfg)
        boris = ToolRunner(ident("boris", ns), "req_test", "dlg_test", emb, cfg)
        assert (await alice.run("get_ticket", {"ticket_id": "T100"}))[1]["status"] == "open"

        status, res = await alice.run("get_ticket", {"ticket_id": "T101"})
        assert res["error"] == "not_found_or_forbidden"

        assert (await olga.run("get_ticket", {"ticket_id": "T101"}))[1]["status"] == "in_progress"

        status, res = await olga.run("get_ticket", {"ticket_id": "T200"})
        assert "PRIVATE-BOREALIS" not in str(res)
        status, res = await boris.run("get_ticket", {"ticket_id": "T100"})
        assert res["error"] == "not_found_or_forbidden"

        assert (await alice.run("get_account", {}))[1]["plan"] == "Team"
        assert (await boris.run("get_account", {}))[1]["plan"] == "Business"
        status, res = await alice.run("get_account", {"tenant_id": "borealis"})
        assert status == "rejected"
        status, res = await alice.run("get_service_status", {"service_id": "upload"})
        assert res["status"] == "degraded" and res["region"] == "eu"
        status, res = await alice.run("unknown_tool", {})
        assert status == "rejected" and res["error"] == "unknown_tool"

    run(body)


def test_http_tool_unavailable(monkeypatch):
    import app.tools as tools
    monkeypatch.setattr(tools, "NIMBUS_URL", "http://127.0.0.1:9")
    ns = "main"

    async def body():
        from app import main
        runner = ToolRunner(ident("alice", ns), "req_test", "dlg_test", main.state["embedder"], main.state["cfg"])
        status, res = await runner.run("get_account", {})
        assert status == "error" and res["error"] == "service_unavailable"

    run(body)


def test_test_namespace_requires_admin_token():
    async def body():
        from conftest import client
        async with client() as c:
            h = headers("alice")
            h["X-Namespace"] = "other"
            r = await c.post("/v1/dialogs", headers=h)
            assert r.status_code == 403
            r = await c.post("/v1/dialogs", headers={"Authorization": "Bearer wrong"})
            assert r.status_code == 401

    run(body)
