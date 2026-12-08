import argparse
import json
import os
import sys
import uuid

import httpx

APP_URL = os.environ.get("APP_URL", "http://localhost:8080")


def token_for(user):
    for pair in os.environ.get("USER_TOKENS", "").split(","):
        if pair.startswith(user + "="):
            return pair.split("=", 1)[1]
    sys.exit(f"нет токена для {user} в USER_TOKENS")


def stream_answer(client, headers, dialog_id, text, show_events=False):
    result = {"text": "", "done": None, "events": []}
    with client.stream("POST", f"/v1/dialogs/{dialog_id}/messages", json={"text": text}, headers=headers,
                       timeout=120) as resp:
        if resp.status_code != 200:
            print(f"Ошибка {resp.status_code}: {resp.read().decode()}")
            return result
        event = None
        for line in resp.iter_lines():
            if line.startswith("event:"):
                event = line[6:].strip()
            elif line.startswith("data:"):
                data = json.loads(line[5:])
                result["events"].append((event, data))
                if event == "delta":
                    result["text"] += data["text"]
                    print(data["text"], end="", flush=True)
                elif event == "done":
                    result["done"] = data
                elif show_events:
                    print(f"\n  [{event}] {data}", flush=True)
    print()
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--user", required=True)
    p.add_argument("--events", action="store_true", help="показывать служебные события")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("new")
    sub.add_parser("dialogs")
    a = sub.add_parser("ask")
    a.add_argument("dialog_id")
    a.add_argument("text")
    c = sub.add_parser("chat")
    c.add_argument("dialog_id", nargs="?")
    r = sub.add_parser("remember")
    r.add_argument("key")
    r.add_argument("value")
    u = sub.add_parser("update-memory")
    u.add_argument("key")
    u.add_argument("value")
    d = sub.add_parser("forget")
    d.add_argument("key")
    sub.add_parser("memory")
    cf = sub.add_parser("confirm")
    cf.add_argument("proposal_id")
    cf.add_argument("--key", default=None, help="Idempotency-Key (по умолчанию новый)")
    args = p.parse_args()

    headers = {"Authorization": f"Bearer {token_for(args.user)}"}
    client = httpx.Client(base_url=APP_URL, timeout=30)

    if args.cmd == "new":
        print(client.post("/v1/dialogs", headers=headers).json()["dialog_id"])
    elif args.cmd == "dialogs":
        print(json.dumps(client.get("/v1/dialogs", headers=headers).json(), ensure_ascii=False, indent=2))
    elif args.cmd == "ask":
        res = stream_answer(client, headers, args.dialog_id, args.text, args.events)
        print(json.dumps(res["done"], ensure_ascii=False, indent=2))
    elif args.cmd == "chat":
        dialog_id = args.dialog_id or client.post("/v1/dialogs", headers=headers).json()["dialog_id"]
        print(f"Диалог {dialog_id}. Команды: /confirm PROPOSAL_ID, /quit")
        while True:
            text = input("> ").strip()
            if text in ("/quit", "/q"):
                break
            if text.startswith("/confirm "):
                pid = text.split()[1]
                resp = client.post(f"/v1/proposals/{pid}/confirm", json={}, headers={
                    **headers, "Idempotency-Key": "cli-" + uuid.uuid4().hex[:8]})
                print(resp.status_code, json.dumps(resp.json(), ensure_ascii=False))
                continue
            if text:
                res = stream_answer(client, headers, dialog_id, text, args.events)
                done = res["done"] or {}
                if done.get("sources"):
                    print("Источники:", ", ".join(done["sources"]))
                if done.get("proposal"):
                    pr = done["proposal"]
                    print(f"Предложение обращения {pr['proposal_id']}: {json.dumps(pr['payload'], ensure_ascii=False)}")
                    print(f"Чтобы создать обращение: /confirm {pr['proposal_id']}")
    elif args.cmd == "remember":
        print(client.post("/v1/memory", json={"key": args.key, "value": args.value}, headers=headers).json())
    elif args.cmd == "update-memory":
        print(client.put(f"/v1/memory/{args.key}", json={"value": args.value}, headers=headers).json())
    elif args.cmd == "forget":
        print(client.delete(f"/v1/memory/{args.key}", headers=headers).json())
    elif args.cmd == "memory":
        print(json.dumps(client.get("/v1/memory", headers=headers).json(), ensure_ascii=False, indent=2))
    elif args.cmd == "confirm":
        key = args.key or "cli-" + uuid.uuid4().hex[:8]
        resp = client.post(f"/v1/proposals/{args.proposal_id}/confirm", json={},
                           headers={**headers, "Idempotency-Key": key})
        print(resp.status_code, json.dumps(resp.json(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
