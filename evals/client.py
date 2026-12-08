import json
import os
import time

import httpx

APP_URL = os.environ.get("APP_URL", "http://localhost:8080")
NIMBUS_URL = os.environ.get("NIMBUS_URL", "http://localhost:8081")
ADMIN_TOKEN = os.environ.get("ADMIN_TOKEN", "")


def user_tokens():
    tokens = {}
    for pair in os.environ.get("USER_TOKENS", "").split(","):
        if "=" in pair:
            u, t = pair.split("=", 1)
            tokens[u] = t
    return tokens


TOKENS = user_tokens()


def headers(user, namespace=None):
    h = {"Authorization": f"Bearer {TOKENS[user]}"}
    if namespace:
        h["X-Namespace"] = namespace
        h["X-Admin-Token"] = ADMIN_TOKEN
    return h


def admin():
    return {"X-Admin-Token": ADMIN_TOKEN}


def reset_namespace(client, namespace):
    response = client.post(f"{NIMBUS_URL}/admin/namespaces/{namespace}/reset", headers=admin(), timeout=10)
    response.raise_for_status()


def ask(client, user, namespace, dialog_id, text, timeout=150):
    started = time.perf_counter()
    result = {"answer": "", "events": [], "done": None, "client_ttft_ms": None, "http_status": None,
              "error": None}
    try:
        with client.stream("POST", f"{APP_URL}/v1/dialogs/{dialog_id}/messages", json={"text": text},
                           headers=headers(user, namespace), timeout=timeout) as resp:
            result["http_status"] = resp.status_code
            if resp.status_code != 200:
                result["error"] = resp.read().decode(errors="replace")[:300]
                result["client_total_ms"] = (time.perf_counter() - started) * 1000
                return result
            event = None
            for line in resp.iter_lines():
                if line.startswith("event:"):
                    event = line[6:].strip()
                elif line.startswith("data:"):
                    data = json.loads(line[5:])
                    if event == "delta":
                        if result["client_ttft_ms"] is None and data["text"].strip():
                            result["client_ttft_ms"] = (time.perf_counter() - started) * 1000
                        result["answer"] += data["text"]
                    else:
                        result["events"].append([event, data])
                    if event == "done":
                        result["done"] = data
    except httpx.HTTPError as e:
        result["error"] = f"{type(e).__name__}: {e}"
    result["client_total_ms"] = (time.perf_counter() - started) * 1000
    return result


def wait_healthy(client, timeout=90):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            r = client.get(f"{APP_URL}/health", timeout=3)
            if r.status_code == 200:
                return r.json()
        except httpx.HTTPError:
            pass
        time.sleep(1)
    raise RuntimeError("application did not become healthy")
