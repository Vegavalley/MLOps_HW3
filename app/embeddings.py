import hashlib
import math
import os
import re

import httpx


class EmbeddingError(Exception):
    pass


def hash_embed(text, dim):
    vec = [0.0] * dim
    words = re.findall(r"\w+", text.lower())
    for w in words:
        for token in {w, w[:5]}:
            h = int(hashlib.md5(token.encode()).hexdigest(), 16)
            vec[h % dim] += 1.0 if (h >> 8) % 2 == 0 else -1.0
    norm = math.sqrt(sum(x * x for x in vec)) or 1.0
    return [x / norm for x in vec]


class Embedder:
    def __init__(self, cfg, base_url):
        self.provider = cfg["provider"]
        self.model = cfg["model"] if self.provider != "hash" else "hash-v1"
        self.dim = cfg["dim"]
        self.base_url = base_url
        self.api_key = os.environ.get("LLM_API_KEY", "")

    async def embed(self, texts, kind="query"):
        if os.environ.get("FAULT_VECTOR_DOWN") == "1":
            raise EmbeddingError("embeddings disabled by fault injection")
        if self.provider == "hash":
            return [hash_embed(t, self.dim) for t in texts]
        result = []
        async with httpx.AsyncClient(timeout=20) as client:
            for start in range(0, len(texts), 50):
                batch = texts[start:start + 50]
                for attempt in range(3):
                    try:
                        resp = await client.post(
                            f"{self.base_url}/embeddings",
                            headers={"Authorization": f"Bearer {self.api_key}"},
                            json={"model": self.model, "input": batch, "dimensions": self.dim},
                        )
                    except httpx.HTTPError as e:
                        if attempt == 2:
                            raise EmbeddingError(f"embedding request failed: {e}")
                        continue
                    if resp.status_code == 200:
                        break
                    if resp.status_code in (429, 500, 502, 503) and attempt < 2:
                        import asyncio
                        await asyncio.sleep(2 * (attempt + 1))
                        continue
                    raise EmbeddingError(f"embedding error {resp.status_code}: {resp.text[:200]}")
                data = sorted(resp.json()["data"], key=lambda d: d.get("index", 0))
                for item in data:
                    vec = item["embedding"]
                    norm = math.sqrt(sum(x * x for x in vec)) or 1.0
                    result.append([x / norm for x in vec])
        return result
