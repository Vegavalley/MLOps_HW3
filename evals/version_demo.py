import json
import os
import sys
from datetime import datetime, timezone

import httpx

from evals.client import APP_URL, ask, headers, wait_healthy

STATE = "results/release/demo_state.json"
LOG = "results/release/switch_rollback.jsonl"


def log(entry):
    os.makedirs("results/release", exist_ok=True)
    entry["at"] = datetime.now(timezone.utc).isoformat()
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    print(json.dumps(entry, ensure_ascii=False, indent=1))


def main():
    cmd = sys.argv[1]
    client = httpx.Client(timeout=60)
    health = wait_healthy(client)
    if cmd == "start":
        d = client.post(f"{APP_URL}/v1/dialogs", headers=headers("alice")).json()["dialog_id"]
        res = ask(client, "alice", None, d, "Сколько дней хранится корзина на Team?")
        os.makedirs("results/release", exist_ok=True)
        json.dump({"dialog_id": d}, open(STATE, "w"))
        log({"step": "start", "app_config": health["config"], "dialog_id": d,
             "request_config_version": res["done"]["config_version"], "status": res["done"]["status"]})
    elif cmd == "check":
        d = json.load(open(STATE))["dialog_id"]
        before = client.get(f"{APP_URL}/v1/dialogs/{d}/messages", headers=headers("alice")).json()
        res = ask(client, "alice", None, d, "А на Business?")
        after = client.get(f"{APP_URL}/v1/dialogs/{d}/messages", headers=headers("alice")).json()
        log({"step": "check", "app_config": health["config"], "dialog_id": d,
             "messages_before": len(before), "messages_after": len(after),
             "request_config_version": res["done"]["config_version"], "status": res["done"]["status"],
             "answer": res["answer"][:300]})


if __name__ == "__main__":
    main()
