import asyncio
import os

import httpx

from app import db, rag
from app.config import load_config
from app.embeddings import Embedder


async def main():
    cfg = load_config()
    async with httpx.AsyncClient(timeout=10) as client:
        response = await client.post(
            os.environ.get("NIMBUS_URL", "http://localhost:8081") + "/admin/seed",
            headers={"X-Admin-Token": os.environ.get("ADMIN_TOKEN", "")},
        )
        response.raise_for_status()
        print("nimbus:", response.status_code, response.text)
    try:
        await db.open_pool()
        await db.init_schema()
        embedder = Embedder(cfg["embeddings"], cfg["llm"]["base_url"])
        stats = await rag.index_documents("data/knowledge.jsonl", embedder, cfg)
        print("knowledge:", stats)
    finally:
        await db.close_pool()


if __name__ == "__main__":
    asyncio.run(main())
