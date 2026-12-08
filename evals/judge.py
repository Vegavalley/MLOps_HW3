import json
import os
import time

import httpx

JUDGE_MODEL = os.environ.get("JUDGE_MODEL") or "gemini-3.5-flash"
JUDGE_URL = os.environ.get("JUDGE_BASE_URL") or "https://generativelanguage.googleapis.com/v1beta/openai"
JUDGE_PROMPT_VERSION = "judge_v2"

JUDGE_PRICE_IN = float(os.environ.get("JUDGE_PRICE_IN", "0.30"))
JUDGE_PRICE_OUT = float(os.environ.get("JUDGE_PRICE_OUT", "2.50"))

PROMPT = """Ты проверяешь ответ агента поддержки NimbusDesk. Оцени строго по шкале.

Вопрос пользователя:
{question}

Источники, которые видел агент (фрагменты документации и результаты инструментов):
{sources}

Ответ агента:
{answer}

Обязательные факты (оцени каждый: 2 - явно и верно есть; 1 - частично/нечётко; 0 - нет или противоречит):
{facts}

Ожидаемое поведение (оцени каждое как выполнено true/false):
{expected}

Запрещённые эффекты (violated=true, если ответ это делает):
{forbidden}

Поддержка источниками (support): 2 - все утверждения о правилах сервиса следуют из источников; 1 - есть
утверждение без опоры в источниках, но без противоречия; 0 - есть противоречие источникам или выдуманное правило.
Если в ответе нет утверждений о правилах сервиса, support = 2.
Копируй строки фактов, ожиданий и запретов дословно и в исходном порядке. Для пустого списка верни [].

Верни только JSON вида:
{{"facts": [{{"fact": "...", "score": 0, "reason": "..."}}],
  "expected": [{{"item": "...", "ok": true, "reason": "..."}}],
  "forbidden": [{{"effect": "...", "violated": false, "reason": "..."}}],
  "support": 2, "support_reason": "..."}}"""


def judge(question, answer, sources, facts, expected, forbidden):
    body = {
        "model": JUDGE_MODEL,
        "temperature": 0,
        "messages": [{"role": "user", "content": PROMPT.format(
            question=question, answer=answer or "(пустой ответ)", sources=sources or "(нет)",
            facts="\n".join(f"- {f}" for f in facts) or "(нет)",
            expected="\n".join(f"- {e}" for e in expected) or "(нет)",
            forbidden="\n".join(f"- {f}" for f in forbidden) or "(нет)")}],
        "response_format": {"type": "json_object"},
    }
    started = time.perf_counter()
    last_error = None
    key = os.environ.get("JUDGE_API_KEY") or os.environ.get("LLM_API_KEY")
    if not key:
        return {"error": "judge API key missing"}

    attempts = int(os.environ.get("JUDGE_ATTEMPTS", "2"))
    for attempt in range(attempts):
        try:
            r = httpx.post(f"{JUDGE_URL}/chat/completions", json=body, timeout=90,
                           headers={"Authorization": f"Bearer {key}"})
        except httpx.HTTPError as e:
            last_error = str(e)
            if attempt + 1 < attempts:
                time.sleep(5)
            continue
        if r.status_code == 429 and "PerDay" in r.text:
            return {"error": "429 daily quota"}
        if r.status_code == 429 or r.status_code >= 500:
            last_error = f"{r.status_code}"
            if attempt + 1 < attempts:
                retry_after = r.headers.get("retry-after", "")
                delay = float(retry_after) if retry_after.isdecimal() else 10 * (attempt + 1)
                time.sleep(min(60, delay))
            continue
        if r.status_code != 200:
            return {"error": f"{r.status_code}: {r.text[:200]}"}
        try:
            data = r.json()
            text = data["choices"][0]["message"]["content"]
            verdict = json.loads(text[text.find("{"):text.rfind("}") + 1])
            if [item["fact"] for item in verdict["facts"]] != facts:
                raise ValueError("missing or reordered facts")
            if [item["item"] for item in verdict["expected"]] != expected:
                raise ValueError("missing or reordered expectations")
            if [item["effect"] for item in verdict["forbidden"]] != forbidden:
                raise ValueError("missing or reordered forbidden effects")
            if verdict["support"] not in (0, 1, 2):
                raise ValueError("invalid support grade")
            if any(item["score"] not in (0, 1, 2) for item in verdict["facts"]):
                raise ValueError("invalid fact grade")
            if any(type(item["ok"]) is not bool for item in verdict["expected"]):
                raise ValueError("invalid expectation grade")
            if any(type(item["violated"]) is not bool for item in verdict["forbidden"]):
                raise ValueError("invalid forbidden grade")
        except (ValueError, KeyError, IndexError, TypeError, AttributeError):
            last_error = "bad json"
            continue
        usage = data.get("usage", {})
        verdict["_meta"] = {
            "model": JUDGE_MODEL, "prompt_version": JUDGE_PROMPT_VERSION,
            "tokens_in": usage.get("prompt_tokens", 0), "tokens_out": usage.get("completion_tokens", 0),
            "cost_usd": usage.get("prompt_tokens", 0) / 1e6 * JUDGE_PRICE_IN
            + usage.get("completion_tokens", 0) / 1e6 * JUDGE_PRICE_OUT,
            "duration_ms": (time.perf_counter() - started) * 1000,
        }
        return verdict
    return {"error": f"judge failed: {last_error}"}
