import uuid

from app import db
from app.tracing import Span


async def is_fault_on(namespace, name):
    row = await db.fetchone("SELECT 1 FROM app.faults WHERE namespace=%s AND name=%s", namespace, name)
    return row is not None


async def index_fact(fact, embedder):
    vec = (await embedder.embed([f"{fact['memory_key']}: {fact['value']}"], kind="document"))[0]
    await db.execute(
        """INSERT INTO vec.memory_index (fact_id, version, namespace, user_id, embedding)
           VALUES (%s,%s,%s,%s,%s::vector) ON CONFLICT DO NOTHING""",
        fact["id"], fact["version"], fact["namespace"], fact["user_id"], db.vector_literal(vec))

    if not await is_fault_on(fact["namespace"], "stale_vector_memory"):
        await db.execute("DELETE FROM vec.memory_index WHERE fact_id=%s AND version < %s",
                         fact["id"], fact["version"])


async def remember(identity, key, value, embedder):
    row = await db.fetchone(
        "SELECT * FROM app.memory_facts WHERE namespace=%s AND user_id=%s AND memory_key=%s",
        identity.namespace, identity.user_id, key)
    if row and not row["deleted"]:
        return await update(identity, key, value, embedder)
    if row and row["deleted"]:
        fact = await db.fetchone(
            """UPDATE app.memory_facts SET value=%s, version=version+1, deleted=false, updated_at=now()
               WHERE id=%s RETURNING *""", value, row["id"])
    else:
        fact = await db.fetchone(
            """INSERT INTO app.memory_facts (id, namespace, user_id, memory_key, value)
               VALUES (%s,%s,%s,%s,%s) RETURNING *""",
            "mem_" + uuid.uuid4().hex[:12], identity.namespace, identity.user_id, key, value)
    await index_fact(fact, embedder)
    return fact


async def update(identity, key, value, embedder):
    fact = await db.fetchone(
        """UPDATE app.memory_facts SET value=%s, version=version+1, updated_at=now()
           WHERE namespace=%s AND user_id=%s AND memory_key=%s AND NOT deleted RETURNING *""",
        value, identity.namespace, identity.user_id, key)
    if fact is None:
        return None
    await index_fact(fact, embedder)
    return fact


async def delete(identity, key):
    fact = await db.fetchone(
        """UPDATE app.memory_facts SET deleted=true, version=version+1, updated_at=now()
           WHERE namespace=%s AND user_id=%s AND memory_key=%s AND NOT deleted RETURNING *""",
        identity.namespace, identity.user_id, key)
    if fact is None:
        return None
    if not await is_fault_on(identity.namespace, "stale_vector_memory"):
        await db.execute("DELETE FROM vec.memory_index WHERE fact_id=%s", fact["id"])
    return fact


async def list_facts(identity):
    return await db.fetch(
        """SELECT id, memory_key, value, version, updated_at FROM app.memory_facts
           WHERE namespace=%s AND user_id=%s AND NOT deleted ORDER BY memory_key""",
        identity.namespace, identity.user_id)


async def recall(identity, query, embedder, cfg, *, query_vector=None):
    mcfg = cfg["memory"]
    async with Span("memory.recall", query=query) as span:
        vec = query_vector if query_vector is not None else (await embedder.embed([query]))[0]
        candidates = await db.fetch(
            """SELECT fact_id, version, 1 - (embedding <=> %s::vector) AS score FROM vec.memory_index
               WHERE namespace=%s AND user_id=%s ORDER BY embedding <=> %s::vector LIMIT %s""",
            db.vector_literal(vec), identity.namespace, identity.user_id, db.vector_literal(vec),
            mcfg["top_k"] * 2)
        result = []
        dropped = []
        for c in candidates:
            fact = await db.fetchone(
                "SELECT * FROM app.memory_facts WHERE id=%s AND user_id=%s AND namespace=%s",
                c["fact_id"], identity.user_id, identity.namespace)
            if fact is None or fact["deleted"] or fact["version"] != c["version"]:
                dropped.append({"fact_id": c["fact_id"], "index_version": c["version"],
                                "reason": "deleted" if fact is None or fact["deleted"] else "stale_version"})
                continue
            if c["score"] < mcfg["min_score"]:
                dropped.append({"fact_id": c["fact_id"], "reason": "low_score", "score": round(c["score"], 3)})
                continue
            result.append({"id": fact["id"], "key": fact["memory_key"], "value": fact["value"],
                           "version": fact["version"], "score": round(c["score"], 4)})
            if len(result) >= mcfg["top_k"]:
                break
        span.set(found=[{"id": r["id"], "version": r["version"], "score": r["score"]} for r in result],
                 dropped=dropped)
        return result


async def rebuild_index(embedder):
    await db.execute("DELETE FROM vec.memory_index")
    facts = await db.fetch("SELECT * FROM app.memory_facts WHERE NOT deleted")
    for fact in facts:
        vec = (await embedder.embed([f"{fact['memory_key']}: {fact['value']}"], kind="document"))[0]
        await db.execute(
            "INSERT INTO vec.memory_index VALUES (%s,%s,%s,%s,%s::vector) ON CONFLICT DO NOTHING",
            fact["id"], fact["version"], fact["namespace"], fact["user_id"], db.vector_literal(vec))
    return len(facts)
