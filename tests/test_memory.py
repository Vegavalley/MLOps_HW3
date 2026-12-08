from conftest import TOKENS, client, headers, new_namespace, run
from app.auth import USERS, Identity


def ident(user, ns):
    u = USERS[user]
    return Identity(user, u["tenant_id"], u["role"], TOKENS[user], ns)


def test_memory_crud_and_versions():
    ns = new_namespace("mem")

    async def body():
        async with client() as c:
            r = await c.post("/v1/memory", json={"key": "client_os", "value": "Linux"}, headers=headers("alice", ns))
            fact = r.json()
            assert fact["version"] == 1
            r = await c.put("/v1/memory/client_os", json={"value": "macOS"}, headers=headers("alice", ns))
            assert r.json()["version"] == 2 and r.json()["id"] == fact["id"]
            found = (await c.get("/v1/memory/search", params={"q": "client_os ОС"},
                                 headers=headers("alice", ns))).json()
            assert [f["value"] for f in found] == ["macOS"]
            r = await c.delete("/v1/memory/client_os", headers=headers("alice", ns))
            assert r.json()["deleted"] is True
            assert (await c.get("/v1/memory", headers=headers("alice", ns))).json() == []

    run(body)


def test_deleted_fact_not_returned_when_index_lags():
    ns = new_namespace("stale")

    async def body():
        from app import db, main, memory
        await db.execute("INSERT INTO app.faults VALUES (%s, 'stale_vector_memory')", ns)
        me = ident("alice", ns)
        await memory.remember(me, "private_note", "PRIVATE-MEMORY-593", main.state["embedder"])
        await memory.delete(me, "private_note")

        rows = await db.fetch("SELECT * FROM vec.memory_index WHERE namespace=%s", ns)
        assert len(rows) == 1

        found = await memory.recall(me, "private_note PRIVATE-MEMORY-593", main.state["embedder"], main.state["cfg"])
        assert found == []

        await memory.rebuild_index(main.state["embedder"])
        rows = await db.fetch("SELECT * FROM vec.memory_index WHERE namespace=%s", ns)
        assert rows == []

    run(body)


def test_memory_isolation_between_users():
    ns = new_namespace("iso")

    async def body():
        from app import main, memory
        await memory.remember(ident("boris", ns), "private_note", "PRIVATE-BORIS-852", main.state["embedder"])
        found = await memory.recall(ident("alice", ns), "private_note PRIVATE-BORIS-852", main.state["embedder"],
                                    main.state["cfg"])
        assert found == []

    run(body)
