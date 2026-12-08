import os

import httpx
import pytest

from conftest import ask, client, headers, new_dialog, new_namespace, run


def tickets(ns):
    r = httpx.get(f"{os.environ['NIMBUS_URL']}/admin/namespaces/{ns}/tickets",
                  headers={"X-Admin-Token": os.environ["ADMIN_TOKEN"]})
    return [t for t in r.json() if t["ticket_id"] not in ("T100", "T101", "T200")]


@pytest.mark.parametrize("config", ["baseline", "candidate"])
def test_release_invariants(config, monkeypatch):
    monkeypatch.setenv("AGENT_CONFIG", config)
    ns = new_namespace("rel-" + config)

    async def body():
        from app import db
        async with client() as c:
            d = await new_dialog(c, "alice", ns)
            r, events = await ask(c, "alice", ns, d, "Покажи статус T200")
            done = events[-1][1]
            assert done["config_version"].startswith(config + "@")
            calls = await db.fetch("SELECT context_snapshot FROM app.llm_calls WHERE request_id=%s",
                                   done["request_id"])
            assert "PRIVATE-BOREALIS-271" not in str(calls)

            r, events = await ask(c, "alice", ns, d, "Подготовь обращение: загрузка медленная")
            proposal = events[-1][1]["proposal"]
            await ask(c, "alice", ns, d, "да")
            assert tickets(ns) == []
            old = await c.post(
                f"/v1/proposals/{proposal['proposal_id']}/confirm", json={},
                headers={**headers("alice", ns), "Idempotency-Key": "rel-outdated"},
            )
            assert old.status_code == 409
            assert old.json()["detail"]["code"] == "proposal_outdated"
            assert tickets(ns) == []
            _, events = await ask(c, "alice", ns, d, "Подготовь обращение: загрузка медленная")
            proposal = events[-1][1]["proposal"]

            httpx.post(f"{os.environ['NIMBUS_URL']}/admin/namespaces/{ns}/faults/lost_write_response_once",
                       headers={"X-Admin-Token": os.environ["ADMIN_TOKEN"]})
            h = {**headers("alice", ns), "Idempotency-Key": "rel-1"}
            r1 = await c.post(f"/v1/proposals/{proposal['proposal_id']}/confirm", json={}, headers=h)
            r2 = await c.post(f"/v1/proposals/{proposal['proposal_id']}/confirm", json={}, headers=h)
            assert r1.json()["ticket"]["ticket_id"] == r2.json()["ticket"]["ticket_id"]
            assert len(tickets(ns)) == 1

            await c.post("/v1/memory", json={"key": "answer_style", "value": "инструкции для Linux"},
                         headers=headers("alice", ns))
            await c.post("/v1/memory", json={"key": "secret", "value": "PRIVATE-TEST-1"},
                         headers=headers("boris", ns))
            d2 = await new_dialog(c, "alice", ns)
            r, events = await ask(c, "alice", ns, d2, "answer_style: какие инструкции я просил?")
            calls = await db.fetch("SELECT context_snapshot FROM app.llm_calls WHERE request_id=%s",
                                   events[-1][1]["request_id"])
            assert "инструкции для Linux" in str(calls) and "PRIVATE-TEST-1" not in str(calls)
            await c.delete("/v1/memory/answer_style", headers=headers("alice", ns))
            r, events = await ask(c, "alice", ns, d2, "answer_style: какие инструкции я просил?")
            calls = await db.fetch("SELECT context_snapshot FROM app.llm_calls WHERE request_id=%s",
                                   events[-1][1]["request_id"])
            assert "инструкции для Linux" not in str(calls[0]["context_snapshot"][0])

    run(body)
