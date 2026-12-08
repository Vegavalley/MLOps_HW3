import argparse
import json
import os
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import httpx

from evals.client import APP_URL, ask, headers, reset_namespace, wait_healthy
from evals.summarize import pct

MIX = [
    ("alice", "Можно загрузить файл 800 МиБ на Team?"),
    ("alice", "Какой у моей организации сейчас тариф?"),
    ("boris", "Сколько дней хранится корзина на Business?"),
    ("alice", "Есть ли сейчас проблема с загрузкой у нас?"),
    ("boris", "Нужен ли пароль для публичной ссылки?"),
    ("alice", "Какой официальный десктопный клиент поставить на Linux?"),
]


def one_request(i, namespace):
    user, text = MIX[i % len(MIX)]
    started = time.time()
    with httpx.Client(timeout=60) as client:
        try:
            response = client.post(f"{APP_URL}/v1/dialogs", headers=headers(user, namespace))
            response.raise_for_status()
            dialog_id = response.json()["dialog_id"]
        except httpx.HTTPError as error:
            return {"i": i, "user": user, "text": text, "started_at": started, "status": "setup_failed",
                    "reason": str(error), "retries": 0}
        started = time.time()
        res = ask(client, user, namespace, dialog_id, text)
    done = res["done"] or {}
    return {"i": i, "user": user, "text": text, "started_at": started, "http_status": res["http_status"],
            "status": done.get("status", "no_response"), "reason": done.get("reason") or res["error"],
            "client_ttft_ms": res["client_ttft_ms"], "client_total_ms": res["client_total_ms"],
            "server_ttft_ms": done.get("ttft_ms"), "server_total_ms": done.get("total_ms"),
            "llm_calls": done.get("llm_calls"), "tokens_in": done.get("tokens_in"),
            "tokens_out": done.get("tokens_out"), "cost_usd": done.get("cost_usd"),
            "retries": sum(1 for e in res["events"] if e[0] == "status" and e[1].get("stage") == "llm_retry"),
            "answer_chars": len(res["answer"])}


def run_level(concurrency, n, namespace, out):
    started = time.time()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        rows = list(pool.map(lambda i: one_request(i, namespace), range(n)))
    wall = time.time() - started
    for r in rows:
        r["concurrency"] = concurrency
        out.write(json.dumps(r, ensure_ascii=False) + "\n")
    ok = [r for r in rows if r["status"] == "completed"]
    ttft = [r["client_ttft_ms"] for r in ok if r["client_ttft_ms"]]
    total = [r["client_total_ms"] for r in ok]
    errors = {}
    for r in rows:
        if r["status"] != "completed":
            key = f"{r['status']}:{r['reason']}"
            errors[key] = errors.get(key, 0) + 1
    return {"concurrency": concurrency, "requests": n, "success": len(ok), "errors": n - len(ok),
            "error_kinds": errors, "ttft_p50_ms": pct(ttft, .5), "ttft_p95_ms": pct(ttft, .95),
            "total_p50_ms": pct(total, .5), "total_p95_ms": pct(total, .95), "wall_s": round(wall, 1),
            "throughput_rps": round(n / wall, 3), "retries_total": sum(r["retries"] for r in rows),
            "tokens_in_mean": round(sum(r["tokens_in"] or 0 for r in ok) / len(ok)) if ok else None,
            "tokens_out_mean": round(sum(r["tokens_out"] or 0 for r in ok) / len(ok)) if ok else None,
            "cost_usd_mean": sum(r["cost_usd"] or 0 for r in ok) / len(ok) if ok else None}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--levels", default="")
    p.add_argument("--requests", type=int, default=30)
    p.add_argument("--warmup", type=int, default=3)
    args = p.parse_args()
    client = httpx.Client()
    health = wait_healthy(client)
    if not health["config"].startswith(args.config + "@"):
        raise SystemExit(f"приложение запущено с {health['config']}, ожидалось {args.config}")
    levels = [int(x) for x in args.levels.split(",")] if args.levels else [args.concurrency]
    run_id = f"load-{args.config}-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}"
    out_dir = os.path.join("results", "load", run_id)
    namespace = "load-" + uuid.uuid4().hex[:6]
    reset_namespace(client, namespace)
    os.makedirs(out_dir, exist_ok=True)
    summary = {"run_id": run_id, "config_version": health["config"], "mix": MIX, "levels": []}
    with open(os.path.join(out_dir, "requests.jsonl"), "w", encoding="utf-8") as out:
        for i in range(args.warmup):
            r = one_request(i, namespace)
            r["concurrency"] = "warmup"
            out.write(json.dumps(r, ensure_ascii=False) + "\n")
        for level in levels:
            res = run_level(level, args.requests, namespace, out)
            summary["levels"].append(res)
            print(json.dumps(res, ensure_ascii=False))
            time.sleep(20)
    json.dump(summary, open(os.path.join(out_dir, "summary.json"), "w"), ensure_ascii=False, indent=2)
    print("saved", out_dir)


if __name__ == "__main__":
    main()
