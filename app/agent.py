"""Groq tool-calling loop: the LLM picks the operations and then explains their results."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

import httpx

from .config import Settings
from .prompts import build_system_prompt
from .sessions import Session, detect_lang
from .tools import TOOL_SPECS, Attachments, Outcome, Toolbox


class GroqError(RuntimeError):
    def __init__(self, kind: str, detail: str = ""):
        super().__init__(f"{kind}: {detail}")
        self.kind, self.detail = kind, detail


class GroqClient:
    """Minimal client for Groq's OpenAI-compatible chat endpoint."""

    def __init__(self, settings: Settings, http: httpx.Client | None = None):
        self.s = settings
        self.http = http or httpx.Client(timeout=settings.groq_timeout_s)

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
                raise GroqError("unavailable", type(e).__name__) from e
            if r.status_code == 200:
                return r.json()["choices"][0]["message"]
            text = r.text[:500]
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
        try:
            for rnd in range(self.s.max_tool_rounds + 1):
                last = rnd == self.s.max_tool_rounds
                choice = "none" if last else ("required" if rnd == 0 and att.any else "auto")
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
                        done[key] = self.tools.run(name, args, att)
                        o = done[key]
                        out.trace.append({"tool": name, "args": args, "status": o.llm.get("status")})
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
        return out
