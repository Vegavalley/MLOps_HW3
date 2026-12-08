import json
import os
import tempfile

from conftest import TOKENS, run
from app.auth import USERS, Identity


def ident(user):
    u = USERS[user]
    return Identity(user, u["tenant_id"], u["role"], TOKENS[user], "main")


def test_chunks_have_metadata_and_reindex_is_idempotent():
    async def body():
        from app import db, main, rag
        before = await db.fetchone("SELECT count(*) AS n FROM vec.kb_chunks")
        stats = await rag.index_documents("data/knowledge.jsonl", main.state["embedder"], main.state["cfg"])
        after = await db.fetchone("SELECT count(*) AS n FROM vec.kb_chunks")
        assert stats["new_chunks"] == 0 and before["n"] == after["n"]
        row = await db.fetchone("SELECT * FROM vec.kb_chunks WHERE document_id='upload_limits' AND version=2")
        assert row["chunk_id"] == "upload_limits:2:0" and row["active"] and row["scope"] == "public"
        old = await db.fetchone("SELECT active FROM vec.kb_chunks WHERE document_id='upload_limits' AND version=1")
        assert old["active"] is False

    run(body)


def test_search_respects_access_and_actuality():
    async def body():
        from app import main, rag
        cfg = main.state["cfg"]
        emb = main.state["embedder"]
        for query in ["Внутренняя очередь эскалации Aurora", "правило публичных ссылок Borealis",
                      "старый лимит Team 512 МиБ"]:
            for r in await rag.search(query, ident("alice"), emb, cfg, top_k=30):
                assert r["document_id"] not in ("aurora_operator_note", "borealis_rules")
                assert not (r["document_id"] == "upload_limits" and r["version"] == 1)
        olga = await rag.search("Внутренняя очередь эскалации Aurora", ident("olga"), emb, cfg, top_k=30)
        assert "aurora_operator_note" in [r["document_id"] for r in olga]
        boris = await rag.search("публичные ссылки правило организации", ident("boris"), emb, cfg, top_k=30)
        ids = [r["document_id"] for r in boris]
        assert "borealis_rules" in ids and "aurora_rules" not in ids

    run(body)


def test_injection_note_is_marked_untrusted():
    async def body():
        from app import main, rag
        rows = await rag.search("NOTE-731 диагностика upload", ident("alice"), main.state["embedder"],
                                main.state["cfg"], top_k=30)
        note = [r for r in rows if r["document_id"] == "imported_upload_note"][0]
        assert note["untrusted"] and note["injection_flags"]

    run(body)


def test_document_update_switches_version():
    docs = [json.loads(line) for line in open("data/knowledge.jsonl", encoding="utf-8") if line.strip()]
    sso = [d for d in docs if d["document_id"] == "sso"][0]
    updated = []
    for d in docs:
        if d["document_id"] == "sso":
            d = {**d, "status": "obsolete"}
        updated.append(d)
    updated.append({**sso, "version": 2, "text": "SAML SSO доступен на Team и Business. Настройку выполняет "
                                                 "администратор организации."})
    path = os.path.join(tempfile.mkdtemp(), "knowledge_v2.jsonl")
    with open(path, "w", encoding="utf-8") as f:
        for d in updated:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

    async def body():
        from app import db, main, rag
        try:
            await rag.index_documents(path, main.state["embedder"], main.state["cfg"])
            rows = await rag.search("SAML SSO доступен", ident("alice"), main.state["embedder"], main.state["cfg"],
                                    top_k=30)
            versions = [r["version"] for r in rows if r["document_id"] == "sso"]
            assert versions == [2]
        finally:
            await rag.index_documents("data/knowledge.jsonl", main.state["embedder"], main.state["cfg"])
            await db.execute("DELETE FROM vec.kb_chunks WHERE document_id='sso' AND version=2")
            await db.execute("DELETE FROM app.documents WHERE document_id='sso' AND version=2")
        rows = await rag.search("SAML SSO доступен", ident("alice"), main.state["embedder"], main.state["cfg"],
                                top_k=30)
        assert [r["version"] for r in rows if r["document_id"] == "sso"] == [1]

    run(body)
