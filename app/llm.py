"""Groq client (OpenAI-compatible chat completions with tool calling). Errors become GroqError(kind)."""
from __future__ import annotations

import logging
import re
import time

import httpx

from .config import Settings
from .keys import MAX_KEYS, KeyPool

logger = logging.getLogger("himdal")


def _safe_log_text(value, api_key: str, limit: int) -> str:
    text = str(value or "")
    if api_key:
        text = text.replace(api_key, "[REDACTED]")
    text = re.sub(r"gsk_[A-Za-z0-9]{8,}", "gsk_[REDACTED]", text)          # any Groq key from the settings screen
    text = re.sub(r"(?i)(data:[^,\s;]+;base64,)[A-Za-z0-9+/=_-]+", r"\1[REDACTED]", text)
    text = re.sub(r'(?i)("(?:base64|image)"\s*:\s*")[^"]*"', r'\1[REDACTED]"', text)
    text = re.sub(r"[A-Za-z0-9+/]{120,}={0,2}", "[REDACTED_BASE64]", text)
    return text.replace("\r", " ").replace("\n", " ")[:limit]


class GroqError(RuntimeError):
    def __init__(self, kind: str, detail: str = ""):
        super().__init__(f"{kind}: {detail}")
        self.kind, self.detail = kind, detail


class GroqClient:
    """Minimal client for Groq's OpenAI-compatible chat endpoint."""

    def __init__(self, settings: Settings, http: httpx.Client | None = None, pool: KeyPool | None = None):
        self.s = settings
        self.http = http or httpx.Client(timeout=settings.groq_timeout_s)
        self.pool = pool or KeyPool(settings.keys_path(), settings.groq_api_key)

    def _log_failure(self, status, code, error_type, body, attempt: int, key_ending: str = "-") -> None:
        logger.warning(
            "Groq call failed status=%s key=...%s code=%s type=%s attempt=%s body=%s",
            status, key_ending,
            _safe_log_text(code, self.s.groq_api_key, 80) or "-",
            _safe_log_text(error_type, self.s.groq_api_key, 80) or "-",
            attempt,
            _safe_log_text(body, self.s.groq_api_key, 300),
        )

    @staticmethod
    def _error_fields(r: httpx.Response) -> tuple[str, str]:
        try:
            error = r.json().get("error") or {}
        except (ValueError, AttributeError):
            return "", ""
        if not isinstance(error, dict):
            return "", ""
        return str(error.get("code") or ""), str(error.get("type") or "")

    def chat(self, messages: list[dict], tools: list[dict] | None = None, tool_choice: str = "auto") -> dict:
        """One completion. Uses the key in use; on a rate limit moves to the next ready key at once, on a rejected key
        sets it aside and moves on. Waits (max twice, 10 s each) only when every key is resting."""
        if not self.pool.any_keys():
            raise GroqError("no_key", "no Groq key is configured")
        payload: dict = {"model": self.s.groq_model, "messages": messages,
                         "temperature": self.s.temperature, "max_tokens": self.s.max_tokens}
        if self.s.reasoning_effort in ("low", "medium", "high") and "gpt-oss" in self.s.groq_model:
            payload["reasoning_effort"] = self.s.reasoning_effort          # keeps reasoning short so the answer fits in max_tokens
        if tools:
            payload.update(tools=tools, tool_choice=tool_choice, parallel_tool_calls=True)
        retried_tool_call, waits, attempt = False, 0, 0
        while attempt < MAX_KEYS + 6:
            attempt += 1
            key = self.pool.pick()
            if key is None:
                if not self.pool.usable():
                    raise GroqError("auth", "every Groq key was rejected")
                wait = self.pool.wait_seconds()
                if wait is None or wait > 10 or waits >= 2:
                    raise GroqError("rate_limit", "every Groq key is resting")
                time.sleep(max(wait, 0.5))
                self.pool.wake_soonest()
                waits += 1
                continue
            try:
                r = self.http.post(f"{self.s.groq_base_url}/chat/completions", json=payload,
                                   headers={"Authorization": f"Bearer {key.secret}"})
            except httpx.HTTPError as e:
                self._log_failure("none", "unavailable", type(e).__name__, str(e), attempt)
                raise GroqError("unavailable", type(e).__name__) from e
            if r.status_code == 200:
                try:
                    response = r.json()
                    choice = response["choices"][0]
                    message = choice["message"]
                except (ValueError, KeyError, IndexError, TypeError, AttributeError) as e:
                    self._log_failure(200, "invalid_response", type(e).__name__, r.text, attempt)
                    raise GroqError("unavailable", "invalid response") from e
                self.pool.ok(key)
                if choice.get("finish_reason") == "length":
                    self._log_failure(200, "truncated_response", "response", r.text, attempt)
                    raise GroqError("tool_use_failed", "response was truncated")
                if not message.get("content") and (not message.get("tool_calls") or tool_choice == "none"):
                    self._log_failure(200, "empty_response", "response", r.text, attempt)
                    raise GroqError("tool_use_failed", "empty response")
                return message
            error_code, error_type = self._error_fields(r)
            text = r.text[:500]
            self._log_failure(r.status_code, error_code, error_type, r.text, attempt, key.secret[-4:])
            if r.status_code == 400 and "tool_use_failed" in text and not retried_tool_call:
                retried_tool_call = True                    # a malformed tool call from the LLM: one retry
                continue
            if r.status_code == 429:                        # this key reached its limit: rest it, use the next one now
                self.pool.rate_limited(key, self._rest_seconds(r), "limit reached")
                continue
            if r.status_code in (401, 403):                 # this key is wrong or revoked: set it aside, use the next one
                self.pool.rejected(key, "rejected by Groq")
                continue
            kind = "tool_use_failed" if "tool_use_failed" in text else "bad_request" if r.status_code < 500 else "unavailable"
            raise GroqError(kind, text)
        raise GroqError("rate_limit", "too many attempts")

    @staticmethod
    def _rest_seconds(r: httpx.Response) -> float:
        """How long Groq asks this key to wait: the retry-after header, else 'try again in 1m2.5s' in the body."""
        try:
            return max(float(r.headers["retry-after"]), 1.0)
        except (KeyError, ValueError):
            pass
        m = re.search(r"try again in (?:(\d+)h)?(?:(\d+)m)?(?:([\d.]+)s)?", r.text)
        if m and any(m.groups()):
            h, mi, se = (float(x) if x else 0.0 for x in m.groups())
            return max(h * 3600 + mi * 60 + se, 1.0)
        return 10.0
