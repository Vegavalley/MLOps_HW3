import json
import os
import sys

import httpx

from evals.client import APP_URL, admin

request_id, name = sys.argv[1], sys.argv[2]
data = httpx.get(f"{APP_URL}/admin/requests/{request_id}/trace", headers=admin(), timeout=10).json()
os.makedirs("results/traces", exist_ok=True)
path = f"results/traces/{name}.json"
json.dump(data, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=2, default=str)
print(path, "spans:", len(data["spans"]), "tools:", len(data["tool_calls"]), "llm:", len(data["llm_calls"]))
