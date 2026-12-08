import argparse
import json
from pathlib import Path

from evals import judge as judge_mod
from evals.run_eval import read_jsonl, score_attempt
from evals.summarize import summarize


def save_attempts(path, attempts):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for attempt in attempts:
            stream.write(json.dumps(attempt, ensure_ascii=False, default=str) + "\n")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--all", action="store_true", help="переоценить шаги другой модели или версии подсказки")
    args = parser.parse_args()
    path = args.run_dir / "attempts.jsonl"
    meta_path = args.run_dir / "meta.json"
    attempts = read_jsonl(path)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    judge_version = {
        "judge_model": judge_mod.JUDGE_MODEL,
        "judge_prompt_version": judge_mod.JUDGE_PROMPT_VERSION,
    }
    changing_judge = any(meta.get(key) not in (None, value) for key, value in judge_version.items())
    if changing_judge and not args.all:
        parser.error("У прогона другая версия судьи. Для её замены укажите --all.")

    if args.all:
        for attempt in attempts:
            for step in attempt.get("steps", []):
                verdict = (step.get("judge") or {}).get("_meta")
                if verdict and (verdict.get("model") != judge_mod.JUDGE_MODEL
                                or verdict.get("prompt_version") != judge_mod.JUDGE_PROMPT_VERSION):
                    step["judge"] = None
            if "checks" in attempt:
                score_attempt(attempt)
        save_attempts(path, attempts)

    meta.update(judge_version)
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    legacy_cases = None
    stop = False
    for attempt in attempts:
        changed = False
        for step in attempt.get("steps", []):
            verdict = step.get("judge")
            if "judge_sources" not in step or (verdict and not verdict.get("error")):
                continue
            if "judge_facts" not in step:
                if legacy_cases is None:
                    case_files = meta.get("cases_files") or [
                        "data/cases_eval.jsonl", "data/cases_dev.jsonl", "evals/cases_own.jsonl"
                    ]
                    legacy_cases = {case["case_id"]: case for file in case_files for case in read_jsonl(file)}
                step["judge_facts"] = legacy_cases[attempt["case_id"]]["steps"][step["index"]].get("required_facts", [])
            verdict = judge_mod.judge(step["text"], step["answer"], step["judge_sources"], step["judge_facts"],
                                      step.get("judge_expected", []), step.get("judge_forbidden", []))
            step["judge"] = verdict
            changed = True
            print(attempt["case_id"], attempt["attempt"], step["index"], verdict.get("error", "ok"), flush=True)
            if verdict.get("error") in {"429 daily quota", "judge API key missing"}:
                stop = True
                break
        if changed:
            score_attempt(attempt)
            save_attempts(path, attempts)
        if stop:
            break

    summarize(args.run_dir)


if __name__ == "__main__":
    main()
