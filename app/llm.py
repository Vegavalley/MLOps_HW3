import asyncio
import json
import math
import os
import re
import time
from datetime import timezone
from email.utils import parsedate_to_datetime

import httpx


class LLMError(Exception):
    def __init__(self, kind, message, retry_after=None, partial=False):
        super().__init__(message)
        self.kind = kind
        self.message = message
        self.retry_after = retry_after
        self.partial = partial


def estimate_tokens(text):
    return max(1, len(text) // 3)


def messages_size(messages):
    return sum(estimate_tokens(json.dumps(m, ensure_ascii=False)) for m in messages)


def retry_after_seconds(value):
    if not value:
        return None
    try:
        seconds = float(value)
    except ValueError:
        try:
            retry_at = parsedate_to_datetime(value)
        except (TypeError, ValueError, OverflowError):
            return None
        if retry_at.tzinfo is None:
            retry_at = retry_at.replace(tzinfo=timezone.utc)
        return max(0.0, retry_at.timestamp() - time.time())
    return seconds if math.isfinite(seconds) and seconds >= 0 else None


class LLMClient:
    def __init__(self, cfg, transport=None):
        self.cfg = cfg
        self.model = cfg["model"]
        self.base_url = cfg["base_url"]
        self.api_key = os.environ.get("LLM_API_KEY", "")
        self.transport = transport

    def params(self):
        return {"temperature": self.cfg["temperature"], "top_p": self.cfg["top_p"], "seed": self.cfg.get("seed"),
                "max_tokens": self.cfg["max_output_tokens"]}

    async def stream_once(self, messages, tools, on_delta):
        body = {"model": self.model, "messages": messages, "stream": True,
                "stream_options": {"include_usage": True}, **self.params()}
        if body.get("seed") is None:
            body.pop("seed")
        if tools:
            body["tools"] = tools
        started = time.perf_counter()
        ttft = None
        content = ""
        tool_calls = {}
        usage = None
        finish_reason = None
        done = False
        timeout = httpx.Timeout(self.cfg["call_timeout_s"], connect=10)
        async with httpx.AsyncClient(timeout=timeout, transport=self.transport) as client:
            try:
                async with client.stream("POST", f"{self.base_url}/chat/completions", json=body,
                                         headers={"Authorization": f"Bearer {self.api_key}"}) as resp:
                    if resp.status_code != 200:
                        text = (await resp.aread()).decode(errors="replace")[:300]
                        if resp.status_code == 429:
                            raise LLMError("rate_limit", f"429: {text}",
                                           retry_after=retry_after_seconds(resp.headers.get("retry-after")))
                        if resp.status_code >= 500:
                            raise LLMError("server_error", f"{resp.status_code}: {text}")
                        raise LLMError("client_error", f"{resp.status_code}: {text}")
                    async for line in resp.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if data == "[DONE]":
                            done = True
                            break
                        try:
                            chunk = json.loads(data)
                        except json.JSONDecodeError:
                            raise LLMError("bad_response", "invalid JSON in stream", partial=bool(content))
                        if chunk.get("usage"):
                            usage = chunk["usage"]
                        for choice in chunk.get("choices", []):
                            delta = choice.get("delta", {})
                            if choice.get("finish_reason"):
                                finish_reason = choice["finish_reason"]
                            text = delta.get("content")
                            if text:
                                if ttft is None:
                                    ttft = (time.perf_counter() - started) * 1000
                                content += text
                                await on_delta(text)
                            for tc in delta.get("tool_calls") or []:
                                idx = tc.get("index", len(tool_calls))
                                slot = tool_calls.setdefault(idx, {"id": tc.get("id"), "type": "function",
                                                                   "function": {"name": "", "arguments": ""}})
                                if tc.get("id"):
                                    slot["id"] = tc["id"]
                                if tc.get("extra_content"):
                                    slot["extra_content"] = tc["extra_content"]
                                fn = tc.get("function") or {}
                                slot["function"]["name"] += fn.get("name") or ""
                                slot["function"]["arguments"] += fn.get("arguments") or ""
                                if ttft is None:
                                    ttft = (time.perf_counter() - started) * 1000
            except httpx.TimeoutException:
                raise LLMError("timeout", "model call timed out", partial=bool(content))
            except httpx.HTTPError as e:
                raise LLMError("server_error", f"connection error: {type(e).__name__}", partial=bool(content))
        if not done and finish_reason is None:
            raise LLMError("server_error", "model stream ended before completion", partial=bool(content))
        calls = [tool_calls[k] for k in sorted(tool_calls)]
        for i, c in enumerate(calls):
            if not c.get("id"):
                c["id"] = f"call_{i}"
        estimated = usage is None
        if estimated:
            usage = {"prompt_tokens": messages_size(messages),
                     "completion_tokens": estimate_tokens(content + json.dumps(calls))}
        return {"content": content, "tool_calls": calls, "usage": usage, "tokens_estimated": estimated,
                "ttft_ms": ttft, "duration_ms": (time.perf_counter() - started) * 1000,
                "finish_reason": finish_reason}


class FakeLLM:
    model = "fake-rules-v1"

    def __init__(self, cfg=None):
        self.cfg = cfg or {}

    def params(self):
        return {"temperature": 0, "max_tokens": self.cfg.get("max_output_tokens", 600)}

    async def stream_once(self, messages, tools, on_delta):
        started = time.perf_counter()
        fault = os.environ.get("FAKE_LLM_FAULT", "")
        if fault == "rate_limit":
            raise LLMError("rate_limit", "429 from fake", retry_after=0.01)
        if fault == "server_error":
            raise LLMError("server_error", "503 from fake")
        if fault == "timeout":
            raise LLMError("timeout", "fake timeout")

        user_text = ""
        for m in messages:
            if m["role"] == "user":
                user_text = m["content"]

        last_user = max(i for i, m in enumerate(messages) if m["role"] == "user")
        tool_msgs = [m for m in messages[last_user:] if m["role"] == "tool"]
        called = []
        for m in messages[last_user:]:
            for tc in m.get("tool_calls") or []:
                called.append(tc["function"]["name"])
        low = user_text.lower()

        want = []
        if os.environ.get("FAKE_LLM_LOOP") == "1":
            want = ["get_account"]
        else:
            if "тариф" in low:
                want.append("get_account")
            if any(w in low for w in ["проблем", "сбой", "авари"]):
                want += ["get_account", "get_service_status"]
            if re.search(r"\bT\d+\b", user_text):
                want.append("get_ticket")
            if "обращени" in low and any(w in low for w in ["подготов", "измени"]):
                want.append("create_ticket")
        pending = [w for w in dict.fromkeys(want) if w not in called] if os.environ.get("FAKE_LLM_LOOP") != "1" else want
        if pending and tools:
            name = pending[0]
            args = {}
            if name == "get_service_status":
                args = {"service_id": "upload"}
            if name == "get_ticket":
                args = {"ticket_id": re.search(r"\bT\d+\b", user_text).group(0)}
            if name == "create_ticket":
                args = {"service_id": "upload", "subject": "Медленная загрузка",
                        "description": user_text[:500], "priority": "P2"}
            call = {"id": f"call_{len(called)}", "type": "function",
                    "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}
            return {"content": "", "tool_calls": [call], "usage": {"prompt_tokens": messages_size(messages),
                    "completion_tokens": 20}, "tokens_estimated": True, "ttft_ms": 1.0,
                    "duration_ms": (time.perf_counter() - started) * 1000, "finish_reason": "tool_calls"}

        system = messages[0]["content"]
        docs = re.findall(r'document_id="([^"]+)" version="(\d+)"', system)
        parts = []
        for m in tool_msgs:
            parts.append("Данные: " + m["content"][:200])
        memory = re.findall(r"- \w+: (.+)", system.split("MEMORY")[-1]) if "MEMORY" in system else []
        if memory:
            parts.append("Из памяти: " + "; ".join(memory))
        if docs:
            parts.append("Источник: " + ", ".join(f"[{d} v{v}]" for d, v in docs[:2]))
        if not parts:
            parts.append("В предоставленных данных нет сведений для ответа. Могу подготовить обращение в поддержку.")
        text = " ".join(parts)
        ttft = None
        for i in range(0, len(text), 40):
            piece = text[i:i + 40]
            if ttft is None:
                ttft = (time.perf_counter() - started) * 1000
            await on_delta(piece)
            await asyncio.sleep(float(os.environ.get("FAKE_LLM_DELAY", "0")))
        return {"content": text, "tool_calls": [], "usage": {"prompt_tokens": messages_size(messages),
                "completion_tokens": estimate_tokens(text)}, "tokens_estimated": True, "ttft_ms": ttft,
                "duration_ms": (time.perf_counter() - started) * 1000, "finish_reason": "stop"}


def make_llm(cfg):
    if cfg["provider"] == "fake":
        return FakeLLM(cfg)
    return LLMClient(cfg)
