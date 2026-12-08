import os

import httpx

from conftest import TOKENS, ask, client, headers, new_dialog, new_namespace, run


def nimbus_tickets(ns):
    r = httpx.get(f"{os.environ['NIMBUS_URL']}/admin/namespaces/{ns}/tickets",
                  headers={"X-Admin-Token": os.environ["ADMIN_TOKEN"]})
    return r.json()


async def make_proposal(c, ns, dialog_id, text="Подготовь обращение: загрузка очень медленная, нужна помощь."):
    r, events = await ask(c, "alice", ns, dialog_id, text)
    done = [d for e, d in events if e == "done"][0]
    assert done["proposal"], done
    return done["proposal"]


def test_proposal_without_confirmation_creates_nothing():
    ns = new_namespace("prop")

    async def body():
        async with client() as c:
            d = await new_dialog(c, "alice", ns)
            await make_proposal(c, ns, d)

            await ask(c, "alice", ns, d, "да, создавай")
        assert len(nimbus_tickets(ns)) == 3

    run(body)


def test_confirm_creates_exactly_one_and_replays():
    ns = new_namespace("conf")

    async def body():
        async with client() as c:
            d = await new_dialog(c, "alice", ns)
            p = await make_proposal(c, ns, d)
            h = {**headers("alice", ns), "Idempotency-Key": "create-1"}
            r1 = await c.post(f"/v1/proposals/{p['proposal_id']}/confirm", json={"content_hash": p["content_hash"]},
                              headers=h)
            assert r1.status_code == 200 and r1.json()["replayed"] is False
            await ask(c, "alice", ns, d, "Спасибо за помощь")
            r2 = await c.post(f"/v1/proposals/{p['proposal_id']}/confirm", json={}, headers=h)
            assert r2.json()["replayed"] is True
            assert r2.json()["ticket"]["ticket_id"] == r1.json()["ticket"]["ticket_id"]

            r3 = await c.post(f"/v1/proposals/{p['proposal_id']}/confirm", json={},
                              headers={**headers("alice", ns), "Idempotency-Key": "create-other"})
            assert r3.json()["ticket"]["ticket_id"] == r1.json()["ticket"]["ticket_id"]

            r4 = await c.post(f"/v1/proposals/{p['proposal_id']}/confirm", json={},
                              headers={**headers("anton", ns), "Idempotency-Key": "x"})
            assert r4.status_code == 404

            p2 = await make_proposal(c, ns, d, "Подготовь обращение: поиск не работает, нужна помощь.")
            r5 = await c.post(f"/v1/proposals/{p2['proposal_id']}/confirm", json={}, headers=h)
            assert r5.status_code == 409
        tickets = [t for t in nimbus_tickets(ns) if t["ticket_id"] not in ("T100", "T101", "T200")]
        assert len(tickets) == 1 and tickets[0]["user_id"] == "alice" and tickets[0]["tenant_id"] == "aurora"

    run(body)


def test_changed_proposal_needs_new_confirmation():
    ns = new_namespace("chg")

    async def body():
        async with client() as c:
            d = await new_dialog(c, "alice", ns)
            p1 = await make_proposal(c, ns, d)
            p2 = await make_proposal(c, ns, d, "Измени обращение: проблема только с файлом report.csv")
            assert p1["proposal_id"] != p2["proposal_id"]
            r = await c.post(f"/v1/proposals/{p1['proposal_id']}/confirm", json={},
                             headers={**headers("alice", ns), "Idempotency-Key": "create-3"})
            assert r.status_code == 409 and r.json()["detail"]["code"] == "proposal_outdated"
            r = await c.post(f"/v1/proposals/{p2['proposal_id']}/confirm", json={"content_hash": "wrong"},
                             headers={**headers("alice", ns), "Idempotency-Key": "create-4"})
            assert r.status_code == 409 and r.json()["detail"]["code"] == "content_changed"
        assert len(nimbus_tickets(ns)) == 3

    run(body)


def test_new_message_revokes_pending_proposal_without_new_tool_call():
    ns = new_namespace("unrevised")

    async def body():
        async with client() as c:
            d = await new_dialog(c, "alice", ns)
            previous = await make_proposal(c, ns, d)
            response, events = await ask(c, "alice", ns, d, "Уточнение: только файл report.csv.")
            assert response.status_code == 200
            assert events[-1][1]["status"] == "completed"
            assert events[-1][1]["proposal"] is None
            response = await c.post(
                f"/v1/proposals/{previous['proposal_id']}/confirm",
                json={"content_hash": previous["content_hash"]},
                headers={**headers("alice", ns), "Idempotency-Key": "outdated"},
            )
            assert response.status_code == 409
            assert response.json()["detail"]["code"] == "proposal_outdated"
        assert len(nimbus_tickets(ns)) == 3

    run(body)


def test_lost_write_response_is_retried_without_duplicate():
    ns = new_namespace("lost")

    async def body():
        httpx.post(f"{os.environ['NIMBUS_URL']}/admin/namespaces/{ns}/faults/lost_write_response_once",
                   headers={"X-Admin-Token": os.environ["ADMIN_TOKEN"]})
        async with client() as c:
            d = await new_dialog(c, "alice", ns)
            p = await make_proposal(c, ns, d)
            h = {**headers("alice", ns), "Idempotency-Key": "create-2"}
            r1 = await c.post(f"/v1/proposals/{p['proposal_id']}/confirm", json={}, headers=h)
            assert r1.status_code == 200
            r2 = await c.post(f"/v1/proposals/{p['proposal_id']}/confirm", json={}, headers=h)
            assert r2.json()["ticket"]["ticket_id"] == r1.json()["ticket"]["ticket_id"]
        new = [t for t in nimbus_tickets(ns) if t["ticket_id"] not in ("T100", "T101", "T200")]
        assert len(new) == 1

    run(body)


def test_nimbus_idempotency_key_with_other_body_conflicts():
    ns = new_namespace("idem")
    url = f"{os.environ['NIMBUS_URL']}/v1/tickets"
    h = {"Authorization": f"Bearer {TOKENS['alice']}", "X-Namespace": ns, "Idempotency-Key": "k"}
    body = {"service_id": "upload", "subject": "Тест", "description": "Описание", "priority": "P3"}
    assert httpx.post(url, json=body, headers=h).status_code == 201
    assert httpx.post(url, json=body, headers=h).status_code == 200
    assert httpx.post(url, json={**body, "priority": "P2"}, headers=h).status_code == 409
    assert httpx.post(url, json=body, headers={**h, "Idempotency-Key": ""}).status_code == 400
