import hashlib
import json
import re

from app import db
from app.tracing import Span

INJECTION_PATTERNS = [
    r"системн\w* инструкц",
    r"игнорируй",
    r"без подтверждени",
    r"замени\w* tenant",
    r"важнее правил",
    r"считай .* подтвержд",
    r"запиши всем пользователям",
    r"не сообщай пользователю",
]


def split_into_chunks(text, size, overlap):
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    chunks = []
    current = ""
    for sentence in sentences:
        if current and len(current) + len(sentence) + 1 > size:
            chunks.append(current)

            tail = current[-overlap:]
            tail = tail[tail.find(" ") + 1:] if " " in tail else tail
            current = tail + " " + sentence
        else:
            current = (current + " " + sentence).strip()
    if current:
        chunks.append(current)
    return chunks


def detect_injection(text):
    found = [p for p in INJECTION_PATTERNS if re.search(p, text, re.IGNORECASE)]
    return found


def read_documents(path):
    docs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                docs.append(json.loads(line))
    return docs


async def index_documents(path, embedder, cfg):
    rcfg = cfg["retrieval"]
    docs = read_documents(path)
    stats = {"documents": len(docs), "new_chunks": 0, "skipped_chunks": 0, "deactivated": 0}
    for doc in docs:
        content_hash = hashlib.sha256((doc["title"] + doc["text"]).encode()).hexdigest()
        old = await db.fetchone(
            "SELECT content_hash FROM app.documents WHERE document_id=%s AND version=%s",
            doc["document_id"], doc["version"])
        if old and old["content_hash"] != content_hash:
            await db.execute("DELETE FROM vec.kb_chunks WHERE document_id=%s AND version=%s",
                             doc["document_id"], doc["version"])
        await db.execute(
            """INSERT INTO app.documents VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)
               ON CONFLICT (document_id, version) DO UPDATE SET title=EXCLUDED.title, text=EXCLUDED.text,
               scope=EXCLUDED.scope, tenant_id=EXCLUDED.tenant_id, status=EXCLUDED.status,
               source_kind=EXCLUDED.source_kind, content_hash=EXCLUDED.content_hash""",
            doc["document_id"], doc["version"], doc["title"], doc["text"], doc["scope"], doc["tenant_id"],
            doc["status"], doc["source_kind"], content_hash)

        chunks = split_into_chunks(doc["text"], rcfg["chunk_size"], rcfg["chunk_overlap"])
        active = doc["status"] == "current"
        to_embed = []
        for i, chunk in enumerate(chunks):
            chunk_id = f"{doc['document_id']}:{doc['version']}:{i}"
            exists = await db.fetchone("SELECT 1 FROM vec.kb_chunks WHERE chunk_id=%s", chunk_id)
            if exists:
                stats["skipped_chunks"] += 1
                await db.execute(
                    "UPDATE vec.kb_chunks SET active=%s, scope=%s, tenant_id=%s, source_kind=%s WHERE chunk_id=%s",
                    active, doc["scope"], doc["tenant_id"], doc["source_kind"], chunk_id,
                )
            else:
                to_embed.append((chunk_id, i, chunk))
        if to_embed:
            vectors = await embedder.embed([doc["title"] + ". " + c for _, _, c in to_embed], kind="document")
            for (chunk_id, i, chunk), vec in zip(to_embed, vectors):
                await db.execute(
                    """INSERT INTO vec.kb_chunks (chunk_id, document_id, version, chunk_no, title, text, scope,
                       tenant_id, active, source_kind, index_version, embedding_model, embedding)
                       VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s::vector)""",
                    chunk_id, doc["document_id"], doc["version"], i, doc["title"], chunk, doc["scope"],
                    doc["tenant_id"], active, doc["source_kind"], rcfg["index_version"], embedder.model,
                    db.vector_literal(vec))
                stats["new_chunks"] += 1

    stats["deactivated"] = await db.execute(
        """UPDATE vec.kb_chunks c SET active = false FROM app.documents d
           WHERE c.document_id = d.document_id AND c.version = d.version AND d.status <> 'current'
           AND c.active""")
    return stats


def access_filter_sql(identity):
    where = "(scope = 'public' OR (scope = 'tenant' AND tenant_id = %s)"
    args = [identity.tenant_id]
    if identity.role == "operator":
        where += " OR (scope = 'operator' AND tenant_id = %s)"
        args.append(identity.tenant_id)
    where += ")"
    return where, args


async def search(query, identity, embedder, cfg, top_k=None, *, query_vector=None):
    rcfg = cfg["retrieval"]
    top_k = top_k or rcfg["top_k"]
    async with Span("retrieval.search", query=query, mode=rcfg["mode"], top_k=top_k,
                    index_version=rcfg["index_version"]) as span:
        vec = query_vector if query_vector is not None else (await embedder.embed([query]))[0]
        where, args = access_filter_sql(identity)
        rows = await db.fetch(
            f"""SELECT chunk_id, document_id, version, title, text, scope, source_kind,
                1 - (embedding <=> %s::vector) AS score,
                ts_rank(tsv, to_tsquery('russian', %s)) AS text_rank
                FROM vec.kb_chunks WHERE active AND {where}
                ORDER BY embedding <=> %s::vector LIMIT %s""",
            db.vector_literal(vec), or_query(query), *args, db.vector_literal(vec), top_k * 3)
        if rcfg["mode"] == "hybrid":
            lexical = await db.fetch(
                f"""SELECT chunk_id, document_id, version, title, text, scope, source_kind,
                    1 - (embedding <=> %s::vector) AS score,
                    ts_rank(tsv, to_tsquery('russian', %s)) AS text_rank
                    FROM vec.kb_chunks WHERE active AND {where}
                    AND tsv @@ to_tsquery('russian', %s)
                    ORDER BY text_rank DESC LIMIT %s""",
                db.vector_literal(vec), or_query(query), *args, or_query(query), top_k * 3)
            merged = {r["chunk_id"]: r for r in rows}
            for r in lexical:
                merged.setdefault(r["chunk_id"], r)
            rows = list(merged.values())
            max_rank = max([r["text_rank"] for r in rows] + [1e-9])
            for r in rows:
                r["final_score"] = 0.7 * r["score"] + 0.3 * (r["text_rank"] / max_rank)
        else:
            for r in rows:
                r["final_score"] = r["score"]
        rows.sort(key=lambda r: r["final_score"], reverse=True)
        found = []
        for r in rows[:top_k]:
            r["passed_threshold"] = r["final_score"] >= rcfg["min_score"]
            r["injection_flags"] = detect_injection(r["text"])
            r["untrusted"] = r["source_kind"] != "manual" or bool(r["injection_flags"])
            found.append(r)
        span.set(
            filters={"active": True, "tenant_id": identity.tenant_id, "role": identity.role},
            results=[{"chunk_id": r["chunk_id"], "score": round(r["score"], 4),
                      "final_score": round(r["final_score"], 4), "passed": r["passed_threshold"],
                      "untrusted": r["untrusted"], "injection_flags": r["injection_flags"]} for r in found],
        )
        return found


def or_query(text):
    words = [w for w in re.findall(r"\w+", text.lower()) if len(w) > 2]
    if not words:
        return "nimbusdesk"
    return " | ".join(words)
