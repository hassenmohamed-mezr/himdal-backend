"""Groq client (OpenAI-compatible chat completions with tool calling). Errors become GroqError(kind)."""
from __future__ import annotations

import logging
import re
import time

import httpx

from .config import Settings

logger = logging.getLogger("himdal")


def _safe_log_text(value, api_key: str, limit: int) -> str:
    text = str(value or "")
    if api_key:
        text = text.replace(api_key, "[REDACTED]")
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

    def __init__(self, settings: Settings, http: httpx.Client | None = None):
        self.s = settings
        self.http = http or httpx.Client(timeout=settings.groq_timeout_s)

    def _log_failure(self, status, code, error_type, body, attempt: int) -> None:
        logger.warning(
            "Groq call failed status=%s code=%s type=%s attempt=%s body=%s",
            status,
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
        if not self.s.groq_api_key:
            raise GroqError("no_key", "GROQ_API_KEY is not set")
        payload: dict = {"model": self.s.groq_model, "messages": messages,
                         "temperature": self.s.temperature, "max_tokens": self.s.max_tokens}
        if self.s.reasoning_effort in ("low", "medium", "high") and "gpt-oss" in self.s.groq_model:
            payload["reasoning_effort"] = self.s.reasoning_effort          # keeps reasoning short so the answer fits in max_tokens
        if tools:
            payload.update(tools=tools, tool_choice=tool_choice, parallel_tool_calls=True)
        for attempt in (1, 2, 3):
            try:
                r = self.http.post(f"{self.s.groq_base_url}/chat/completions", json=payload,
                                   headers={"Authorization": f"Bearer {self.s.groq_api_key}"})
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
                if choice.get("finish_reason") == "length":
                    self._log_failure(200, "truncated_response", "response", r.text, attempt)
                    raise GroqError("tool_use_failed", "response was truncated")
                if not message.get("content") and (not message.get("tool_calls") or tool_choice == "none"):
                    self._log_failure(200, "empty_response", "response", r.text, attempt)
                    raise GroqError("tool_use_failed", "empty response")
                return message
            error_code, error_type = self._error_fields(r)
            text = r.text[:500]
            self._log_failure(r.status_code, error_code, error_type, r.text, attempt)
            if r.status_code == 400 and "tool_use_failed" in text and attempt == 1:
                continue                                    # a malformed tool call from the LLM: one retry
            if r.status_code == 429 and attempt < 3:        # free-tier burst limit: wait a little and retry (twice at most)
                time.sleep(self._retry_after(r))
                continue
            kind = {401: "auth", 403: "auth", 429: "rate_limit"}.get(r.status_code, "tool_use_failed" if "tool_use_failed" in text
                                                                      else "bad_request" if r.status_code < 500 else "unavailable")
            raise GroqError(kind, text)
        raise GroqError("tool_use_failed")


    @staticmethod
    def _retry_after(r: httpx.Response) -> float:
        try:
            return min(max(float(r.headers.get("retry-after", "2")), 1.0), 10.0)
        except ValueError:
            return 2.0
