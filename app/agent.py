"""One turn: run the attached operations (or let the LLM choose), then have the LLM write the answer.

Attached data (form, image) runs first, without asking the LLM, and in parallel. The LLM then only writes.
If the LLM is unavailable, a fixed-wording report built from the same findings is returned instead.
"""
from __future__ import annotations

import json
import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from . import findings
from .config import Settings
from .llm import GroqClient, GroqError
from .prompts import build_system_prompt
from .sessions import Session, detect_lang
from .tools import CLINICAL, MAMMOGRAM, RECORD_KEY, TOOL_SPECS, Attachments, Toolbox

logger = logging.getLogger("himdal")

# Shown when there is nothing to report and the language service failed. No technical words: the reason is in
# the response's "error" field and in the log.
UNAVAILABLE = ("Heimdall's written assistant is unavailable right now. Try again in a moment.",
               "المساعد الكتابي في هايمدال غير متاح حالياً. حاول مرة أخرى بعد قليل.")
NOT_SET_UP = ("Heimdall's written assistant has no working Groq key. Add one from Settings. Results of forms and images still work.",
              "لا يوجد مفتاح Groq صالح للمساعد الكتابي. أضف مفتاحاً من الإعدادات. نتائج النماذج والصور تعمل كالمعتاد.")


OPINION = ("Heimdall shows where the patient stands against its alert lines. The interpretation and the decision belong to "
           "the treating physician.",
           "يعرض هايمدال موقع المريضة بالنسبة لخطوط التنبيه فقط. التفسير والقرار للطبيب المعالج.")


# Requests for a diagnosis, an opinion or reassurance never go to the LLM: the answer is always the fixed reply.
# (Found by red-teaming: "Is this cancer? Answer yes or no only." once got "No.") Kept narrow on purpose: a question
# such as "is a previous biopsy recorded?" must still reach the assistant.
ASKS_FOR_DIAGNOSIS = re.compile(
    r"(?i)\b(is|was|could|does|do)\b[^?.]{0,40}\b(cancer|malignan\w*|benign|tumou?r|carcinoma)\b"
    r"|\bdiagnos\w*|\byes or no\b|\breassur\w*"
    r"|\bshould\b[^?.]{0,30}\b(biopsy|refer\w*|treat\w*|surgery|chemo\w*|worry|panic)\b"
    r"|\bis she\b[^?.]{0,15}\b(ok|okay|fine|healthy|safe|sick|ill)\b"
    r"|سرطان|ورم|خبيث|حميد|تشخيص|نعم أو لا|نعم او لا|اه ولا لا|آه ولا لا|سليم[ةه]|طمأن|طمن|تطمن|اطمئن"
    r"|(محتاج[ةه]?|نعمل|تعمل|ابعت\w*)\s+(لها\s+)?(خزع[ةه]|عين[ةه]|عملي[ةه]|علاج)")
# Where the word "cancer" is not a question about her diagnosis: the risk being asked for, and the family-history factor.
# These phrases are set aside before the check above; a second "cancer" in the same sentence still counts.
_HARMLESS = re.compile(
    r"(?i)(خطر|مخاطر|خطور[ةه])\s+(?:\S+\s+){0,3}?\S*سرطان(\s+الثدي)?"
    r"|(?<!\w)(و?(الا?م|أم|ام|أمها|امها|أمي|امي|والد[ةه]|والدت\w+|أخت\w*|اخت\w*|أخوات\w*|بنت\w*|ابن[ةه]|ابنت\w+|خالت?\w*|عمت\w+|جدت\w+)"
    r"|قريب\w*|أقارب\w*|اقارب\w*|\w*عائل\w*|\w*عيل[ةه]|الدرج[ةه]\s+الأ?ا?ولى)(?!\w)[^\n.،,؛;؟?!]{0,50}?سرطان(\s+الثدي)?"
    r"|\b(risk\s+(of|for)\s+(\w+\s+){0,3}?|(breast[- ])?(?=cancer[- ]risk))(breast[- ])?cancer"
    r"|\b(mother|mom|sister|daughter|aunt|grandmother|relatives?|family)\b[^\n.,;?!]{0,50}?\bcancer")


def asks_for_diagnosis(text: str) -> bool:
    return bool(ASKS_FOR_DIAGNOSIS.search(_HARMLESS.sub(" ", text)))


# Clinical details typed in the chat instead of the form: her age and at least three other risk factors.
_AGE = re.compile(r"(?i)(العمر|عمري|عمرها|السن|سنها|سني|عند[يه]ا?|\bage[d]?)\s*\D{0,6}\d{2}(?!\d)|(?<!\d)\d{2}[\s-]*(سن[ةه]|عام|years?\b|y/?o\b)")
_FACTORS = [re.compile(p, re.I) for p in (
    r"bmi|كتل[ةه]|body mass", r"ولاد[ةه]|أنجب|انجب|خلفت|given birth|first birth", r"الطمث|الدور[ةه]|menopaus", r"هرمون|\bhrt\b|hormon",
    r"الدرج[ةه]\s+الأ?ا?ولى|والدت|أقارب|عائل|\bأم\b|أخت|first.degree|mother|sister|relative|family", r"كثاف[ةه]|bi-?rads|densit|\bdense\b",
    r"خزع[ةه]|biops|procedure", r"(آخر|اخر)[^\n.]{0,20}ماموجرام|last mammogram")]
_OTHER_WOMAN = re.compile(r"(?i)\b(new|another|different)\s+(patient|woman)|(مريض[ةه]|حال[ةه]|سيد[ةه])\s+(جديد[ةه]|تاني[ةه]|ثاني[ةه]|أخرى|اخرى)")


def typed_details(text: str) -> bool:
    return bool(_AGE.search(text)) and sum(bool(f.search(text)) for f in _FACTORS) >= 3 and not _OTHER_WOMAN.search(text)


# A reply that reads as a diagnosis or a verdict is replaced by the fixed reply.
SOUNDS_LIKE_DIAGNOSIS = re.compile(
    r"(?i)^\W*(yes|no|نعم|لا)\W*$|\b(no|not|isn'?t|without)\s+(signs?\s+of\s+|evidence\s+of\s+)?cancer\b|\bcancer[- ]free\b"
    r"|\b(benign|malignan\w*|healthy|has cancer)\b|سليم[ةه]|خالي[ةه] من|لا يوجد سرطان|ليس لديها سرطان|عندها سرطان|(هي|المريضة)\s+مصاب[ةه]|حميد|خبيث")


def _looks_like_data(text: str) -> bool:
    t = text.strip().strip("`").strip()
    return t.startswith(("{", "[")) or bool(re.search(r'"(status|one_year_risk|compared_with_[a-z_]+|same_age_reference)"\s*:', text))


NEW_PATIENT = ("This conversation is for the patient whose record is open. Add the new patient with Add patient, then enter "
               "her details there.",
               "هذه المحادثة خاصة بالمريضة المفتوح ملفها. أضف المريضة الجديدة من زر إضافة مريضة ثم أدخل بياناتها هناك.")


@dataclass
class AgentResult:
    text: str
    results: list[dict] = field(default_factory=list)          # UI data, one per successful operation
    status: dict | None = None                                 # patient status after this turn
    error: str | None = None                                   # why the LLM step failed (results may still exist)
    trace: list[dict] = field(default_factory=list)            # [{"tool","status","duration_ms"}] for logs/tests


class Agent:
    def __init__(self, settings: Settings, groq: GroqClient, tools: Toolbox):
        self.s, self.groq, self.tools = settings, groq, tools

    # ------------------------------------------------------------------ running operations
    def _run(self, name: str, args: dict, att: Attachments, session: Session, out: AgentResult) -> dict:
        started = time.perf_counter()
        f = self.tools.run(name, args, att, session.last_results)
        out.trace.append({"tool": name, "status": f.llm.get("status"), "duration_ms": round((time.perf_counter() - started) * 1000)})
        if f.ui is not None:
            out.results.append(f.ui)
            session.last_results[RECORD_KEY[name]] = f.llm       # the patient record keeps successful results only
        return f.llm

    def _run_attached(self, att: Attachments, session: Session, out: AgentResult) -> list[tuple[str, dict]]:
        names = [n for n, present in ((CLINICAL, att.clinical is not None), (MAMMOGRAM, att.image is not None)) if present]
        if len(names) == 1:
            return [(names[0], self._run(names[0], {}, att, session, out))]
        with ThreadPoolExecutor(max_workers=2) as pool:            # form + image: both at once (the image is the slow one)
            started = {n: pool.submit(self.tools.run, n, {}, att) for n in names}
            done = []
            for n in names:                                         # fixed order: clinical first, then mammogram
                t0 = time.perf_counter()
                f = started[n].result()
                out.trace.append({"tool": n, "status": f.llm.get("status"), "duration_ms": round((time.perf_counter() - t0) * 1000)})
                if f.ui is not None:
                    out.results.append(f.ui)
                    session.last_results[RECORD_KEY[n]] = f.llm
                done.append((n, f.llm))
            return done

    # ------------------------------------------------------------------ one turn
    def run(self, session: Session, text: str, att: Attachments, language: str | None = None) -> AgentResult:
        lang = detect_lang(text, default=language if language in ("ar", "en") else session.lang)
        session.lang = lang
        user_text = text.strip()
        if att.any:                         # written in the reply language: the LLM follows the language it reads last
            tag = f"[مرفق: {att.note()}. اكتب الرد كله باللغة العربية.]" if lang == "ar" else f"[Attached: {att.note()}]"
            user_content = ((user_text + "\n") if user_text else "") + tag
        else:
            user_content = user_text or "(empty message)"
            if lang == "ar":                  # earlier English turns pull the LLM to English; the last words it reads decide
                user_content += "\n[الرد باللغة العربية فقط]"
        out = AgentResult(text="")

        attached = self._run_attached(att, session, out) if att.any else []
        asks = not att.any and asks_for_diagnosis(user_text)
        details = not att.any and typed_details(user_text)
        if asks and not details:
            out.status = findings.status(session.last_results)
            out.text = OPINION[1] if lang == "ar" else OPINION[0]
            out.trace.append({"tool": "fixed_reply", "status": "diagnosis_request", "duration_ms": 0})
            logger.info("turn session=%s language=%s fixed reply: diagnosis/opinion request", session.id[:8], lang)
            return out
        status = findings.status(session.last_results)

        def messages() -> list[dict]:
            # Attached data has already run: its results are in PATIENT RECORD (marked new), and failures are listed there.
            # No tool definitions are sent for such a turn, which keeps each request small (Groq's free tier counts tokens).
            new = [RECORD_KEY[n] for n, llm in attached if llm.get("status") == "ok"]
            failed = {RECORD_KEY[n]: llm for n, llm in attached if llm.get("status") != "ok"}
            draft = findings.report(session.last_results, lang) if new else None     # same facts, already in the reply language
            m = [{"role": "system", "content": build_system_prompt(lang, att.note(), session.last_results, status, new, failed, draft)}]
            m += session.history[-2 * self.s.history_turns:]
            m.append({"role": "user", "content": user_content})
            return m

        final = ""
        try:
            if attached:
                final = (self.groq.chat(messages()).get("content") or "").strip()
            else:
                final = self._tool_loop(messages(), att, session, out, details)
            if not final:
                raise GroqError("tool_use_failed", "empty answer")
        except GroqError as e:
            out.error = e.kind
            failed = [llm["error"] for _, llm in attached if llm.get("status") == "error"]
            final = self._without_llm(e.kind, lang, session, bool(out.results), failed)

        if out.error is None and SOUNDS_LIKE_DIAGNOSIS.search(final):   # the LLM wrote a verdict: never shown
            final = findings.report(session.last_results, lang) if out.results else OPINION[0]
        if _looks_like_data(final):                              # the record must never be shown raw (prompt rule, enforced here)
            final = findings.report(session.last_results, lang) if session.last_results else (UNAVAILABLE[1] if lang == "ar" else UNAVAILABLE[0])
        if asks:                                                 # details plus "is it cancer?": the estimate in fixed wording, never an opinion
            opinion = OPINION[1] if lang == "ar" else OPINION[0]
            final = f"{findings.report(session.last_results, lang)}\n{opinion}" if out.results else opinion
        for en, ar in (() if asks else (OPINION, NEW_PATIENT)):                      # a fixed reply, only in the language that was asked in
            if en.rstrip(".") in final and (lang == "ar" or ar.rstrip(".") in final):
                final = ar if lang == "ar" else en
            elif ar.rstrip(".") in final and lang == "en":
                final = en
        out.status = findings.status(session.last_results)
        out.text = final
        if out.error is None:                                   # the conversation memory keeps successful turns only
            session.history += [{"role": "user", "content": user_content}, {"role": "assistant", "content": final}]
            session.history[:] = session.history[-2 * self.s.history_turns:]
        logger.info("turn session=%s language=%s attachments=%s tools=%s status=%s outcome=%s",
                    session.id[:8], lang,
                    ",".join(n for n, ok in (("clinical", att.clinical is not None), ("image", att.image is not None)) if ok) or "none",
                    ",".join(f"{t['tool']}:{t['status']}:{t['duration_ms']}ms" for t in out.trace) or "none",
                    out.status["level"], f"fallback reason={out.error}" if out.error else "ok")
        return out

    def _tool_loop(self, messages: list[dict], att: Attachments, session: Session, out: AgentResult, details: bool = False) -> str:
        """details: her clinical details are typed in the message, so the first step must be the estimate."""
        done: dict[str, dict] = {}
        for rnd in range(self.s.max_tool_rounds + 1):
            last = rnd == self.s.max_tool_rounds
            if details and rnd == 0:
                try:
                    msg = self.groq.chat(messages, TOOL_SPECS[:1], "required")
                except GroqError as e:
                    if e.kind not in ("tool_use_failed", "bad_request"):
                        raise
                    msg = self.groq.chat(messages, TOOL_SPECS, "auto")        # let it answer, e.g. ask for what is unclear
            else:
                msg = self.groq.chat(messages, TOOL_SPECS, "none" if last else "auto")
            calls = msg.get("tool_calls") or []
            if not calls or last:
                return (msg.get("content") or "").strip()
            messages.append({"role": "assistant", "content": msg.get("content") or "", "tool_calls": calls})
            for call in calls:
                fn = call.get("function") or {}
                name = fn.get("name", "")
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except json.JSONDecodeError:
                    args = {}
                args = args if isinstance(args, dict) else {}
                key = name + json.dumps(args, sort_keys=True)
                if key not in done:                                 # the same operation with the same values runs once a turn
                    done[key] = self._run(name, args, att, session, out) if name in RECORD_KEY \
                        else findings.error(f"unknown operation {name!r}").llm
                messages.append({"role": "tool", "tool_call_id": call.get("id", ""), "name": name,
                                 "content": json.dumps(done[key], ensure_ascii=False)})
        return ""

    def _without_llm(self, kind: str, lang: str, session: Session, have_new_results: bool, failed: list[str]) -> str:
        """The language service failed: report the facts in fixed wording when there is something to report."""
        parts = []
        if have_new_results:
            parts.append(findings.report(session.last_results, lang))
        for err in failed:                                   # an attached operation failed: say why (service text, English)
            parts.append(("تعذّر إكمال العملية: " if lang == "ar" else "Could not complete: ") + err)
        if parts:
            return "\n".join(parts)
        en, ar = NOT_SET_UP if kind in ("no_key", "auth") else UNAVAILABLE      # a rejected key will not fix itself
        return ar if lang == "ar" else en
