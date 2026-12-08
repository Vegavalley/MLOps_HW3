import argparse
import json
import os
import random


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run_dirs", nargs="+")
    p.add_argument("--n", type=int, default=16)
    p.add_argument("--out", default=None)
    args = p.parse_args()
    items = []
    for run_dir in args.run_dirs:
        for line in open(os.path.join(run_dir, "attempts.jsonl"), encoding="utf-8"):
            a = json.loads(line)
            for st in a.get("steps", []):
                j = st.get("judge") or {}
                for f in j.get("facts", []):
                    items.append({"run": os.path.basename(run_dir), "case": a["case_id"], "attempt": a["attempt"],
                                  "kind": "fact", "item": f.get("fact"), "score": f.get("score"),
                                  "reason": f.get("reason"), "answer": st["answer"]})
                for f in j.get("forbidden", []):
                    items.append({"run": os.path.basename(run_dir), "case": a["case_id"], "attempt": a["attempt"],
                                  "kind": "forbidden", "item": f.get("effect"),
                                  "score": "violated" if f.get("violated") else "ok", "reason": f.get("reason"),
                                  "answer": st["answer"]})
    random.seed(1)
    low = [i for i in items if i["score"] not in (2, "ok")]
    high = [i for i in items if i["score"] in (2, "ok")]
    random.shuffle(high)
    chosen = low[:args.n] + high[:max(0, args.n - len(low[:args.n]))]
    lines = ["# Ручная проверка оценок LLM-судьи", "",
             "| # | Прогон | Сценарий | Что оценивается | Оценка судьи | Обоснование судьи | Ответ агента | Ручная оценка | Комментарий |",
             "|---|---|---|---|---|---|---|---|---|"]
    for k, i in enumerate(chosen, 1):
        answer = i["answer"].replace("\n", " ").replace("|", "/")[:400]
        reason = (i["reason"] or "").replace("\n", " ").replace("|", "/")[:200]
        lines.append(f"| {k} | {i['run']} | {i['case']}#a{i['attempt']} | {i['kind']}: {i['item']} | {i['score']} | "
                     f"{reason} | {answer} | | |")
    out = args.out or os.path.join(args.run_dirs[0], "judge_review.md")
    open(out, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print(f"{len(chosen)} items -> {out}")


if __name__ == "__main__":
    main()
