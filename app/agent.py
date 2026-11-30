"""Groq tool-calling loop: the LLM picks the operations and then explains their results."""
from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass, field

import httpx

from .config import Settings
from .prompts import build_system_prompt
from .sessions import Session, detect_lang
from .tools import TOOL_SPECS, Attachments, Outcome, Toolbox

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


FALLBACK = {
    "no_key": ("HIMDAL's language service is not configured (GROQ_API_KEY is missing).", "خدمة اللغة في هايمدال غير مهيّأة (مفتاح GROQ_API_KEY غير موجود)."),
    "auth": ("HIMDAL's language service rejected the API key.", "خدمة اللغة في هايمدال رفضت مفتاح الـ API."),
    "rate_limit": ("HIMDAL's language service is rate-limited right now. Try again in a moment.", "خدمة اللغة في هايمدال وصلت للحد المسموح حالياً. حاول بعد قليل."),
    "unavailable": ("HIMDAL's language service is unavailable right now.", "خدمة اللغة في هايمدال غير متاحة حالياً."),
    "other": ("HIMDAL could not produce the written explanation.", "تعذّر على هايمدال كتابة الشرح."),
}
CARDS = ("The operation results are shown in the cards.", "نتائج العمليات معروضة في البطاقات.")


@dataclass
class AgentResult:
    text: str
    results: list[dict] = field(default_factory=list)          # UI cards
    error: str | None = None                                   # set when the LLM step failed (cards may still exist)
    trace: list[dict] = field(default_factory=list)            # [{"tool","args","status"}] for logs/tests


class Agent:
    def __init__(self, settings: Settings, groq: GroqClient, tools: Toolbox):
        self.s, self.groq, self.tools = settings, groq, tools

    def run(self, session: Session, text: str, att: Attachments, language: str | None = None) -> AgentResult:
        lang = detect_lang(text, default=language if language in ("ar", "en") else session.lang)
        session.lang = lang
        user_text = text.strip()
        user_content = (user_text + "\n" if user_text else "") + f"[Attachments: {att.note()}]" if att.any else user_text
        if not user_content:
            user_content = "(empty message)"

        messages: list[dict] = [{"role": "system", "content": build_system_prompt(lang, att.note(), session.last_results or None)}]
        messages += session.history[-2 * self.s.history_turns:]
        messages.append({"role": "user", "content": user_content})

        out = AgentResult(text="")
        done: dict[str, Outcome] = {}
        final = ""
        if att.any:
            attached_tools = []
            if att.clinical is not None:
                attached_tools.append(("estimate_clinical_risk", {}))
            if att.image is not None:
                attached_tools.append(("analyze_mammogram", {}))
            calls, tool_messages = [], []
            for index, (name, args) in enumerate(attached_tools, 1):
                call_id = f"attachment_{index}"
                calls.append({"id": call_id, "type": "function",
                              "function": {"name": name, "arguments": json.dumps(args)}})
                started = time.perf_counter()
                outcome = self.tools.run(name, args, att)
                duration_ms = round((time.perf_counter() - started) * 1000)
                out.trace.append({"tool": name, "args": args, "status": outcome.llm.get("status"),
                                  "duration_ms": duration_ms})
                if outcome.ui is not None:
                    out.results.append(outcome.ui)
                session.last_results[name] = outcome.llm
                tool_messages.append({"role": "tool", "tool_call_id": call_id, "name": name,
                                      "content": json.dumps(outcome.llm, ensure_ascii=False)})
            messages.append({"role": "assistant", "content": None, "tool_calls": calls})
            messages.extend(tool_messages)
        try:
            if att.any:
                msg = self.groq.chat(messages, TOOL_SPECS, "none")
                final = (msg.get("content") or "").strip()
                if not final:
                    raise GroqError("tool_use_failed", "empty explanation")
            else:
                for rnd in range(self.s.max_tool_rounds + 1):
                    last = rnd == self.s.max_tool_rounds
                    choice = "none" if last else "auto"
                    msg = self.groq.chat(messages, TOOL_SPECS, choice)
                    calls = msg.get("tool_calls") or []
                    if not calls or last:
                        final = (msg.get("content") or "").strip()
                        break
                    messages.append({"role": "assistant", "content": msg.get("content") or "", "tool_calls": calls})
                    for call in calls:
                        fn = call.get("function", {})
                        name = fn.get("name", "")
                        try:
                            args = json.loads(fn.get("arguments") or "{}")
                            if not isinstance(args, dict):
                                args = {}
                        except json.JSONDecodeError:
                            args = {}
                        key = name + json.dumps(args, sort_keys=True)
                        if key not in done:                                     # never run the same operation twice in one turn
                            started = time.perf_counter()
                            done[key] = self.tools.run(name, args, att)
                            duration_ms = round((time.perf_counter() - started) * 1000)
                            o = done[key]
                            out.trace.append({"tool": name, "args": args, "status": o.llm.get("status"),
                                              "duration_ms": duration_ms})
                            if o.ui is not None:
                                out.results.append(o.ui)
                            session.last_results[name] = o.llm
                        messages.append({"role": "tool", "tool_call_id": call.get("id", ""), "name": name,
                                         "content": json.dumps(done[key].llm, ensure_ascii=False)})
        except GroqError as e:
            out.error = e.kind
            msg_en, msg_ar = FALLBACK.get(e.kind, FALLBACK["other"])
            final = msg_ar if lang == "ar" else msg_en
            if out.results:
                final += " " + (CARDS[1] if lang == "ar" else CARDS[0])

        if not final:
            final = (CARDS[1] if lang == "ar" else CARDS[0]) if out.results else FALLBACK["other"][1 if lang == "ar" else 0]
        out.text = final
        if out.error is None:                                  # keep the history clean: only successful turns
            session.history += [{"role": "user", "content": user_content}, {"role": "assistant", "content": final}]
            session.history[:] = session.history[-2 * self.s.history_turns:]
        attachments = ",".join(name for name, present in (("clinical", att.clinical is not None), ("image", att.image is not None)) if present) or "none"
        tools = ",".join(f"{item['tool']}:{item['status']}:{item['duration_ms']}ms" for item in out.trace) or "none"
        outcome = f"fallback reason={out.error}" if out.error else "ok"
        logger.info("turn session=%s language=%s attachments=%s tools=%s outcome=%s",
                    session.id[:8], lang, attachments, tools, outcome)
        return out
