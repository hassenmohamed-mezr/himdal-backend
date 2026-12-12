"""Raw service output -> what a doctor or a clinic secretary needs to know about the patient.

The LLM only ever sees these findings: patient facts in plain words, no model names, no calibration, no validation
statistics, no internal identifiers. The same findings give the patient's status (the UI's horizon) and a written
report that needs no LLM (used when the language service is unavailable).
"""
from __future__ import annotations

from dataclasses import dataclass

from .schemas import PATIENT_FIELDS, label, value_text

DISCLAIMER = ("Decision support, not a diagnosis. The physician decides.",
              "هذه مساعدة في اتخاذ القرار وليست تشخيصاً. القرار للطبيب.")

# Risk-service warning codes -> plain notes. Unknown codes are dropped (they may carry internals).
_NOTES = {
    "menopause_overridden_by_age": ("At 55 or older she is counted as postmenopausal for this estimate.",
                                    "في عمر 55 أو أكثر تُحسب بعد انقطاع الطمث في هذا التقدير."),
    "menopause_inferred_from_age": ("Menopause was not recorded; at 55 or older she is counted as postmenopausal.",
                                    "لم يُسجَّل انقطاع الطمث؛ في عمر 55 أو أكثر تُحسب بعد انقطاع الطمث."),
    "out_of_training_distribution": ("Being postmenopausal before 45 is uncommon, so this estimate is less certain for her.",
                                     "انقطاع الطمث قبل 45 غير شائع، لذلك هذا التقدير أقل يقيناً في حالتها."),
    "many_unknown_fields": ("Many factors are not recorded, so the estimate mostly reflects her age.",
                            "عوامل كثيرة غير مسجلة، لذلك يعكس التقدير عمرها في الغالب."),
}
_SETTING = {"balanced": "standard", "high_sensitivity": "more sensitive", "high_specificity": "more specific"}
# Grouped so "not recorded" lists what a person would ask for, not the conditional sub-fields.
_ASK_FOR = ("bmi", "has_given_birth", "is_postmenopausal", "first_degree_relatives_with_breast_cancer",
            "breast_density", "prior_breast_procedure", "last_mammogram_result")


@dataclass
class Finding:
    llm: dict           # facts for the LLM (and the session memory)
    ui: dict            # {"tool","status","data"} for the screen


# ------------------------------------------------------------------------------------------------ clinical
def clinical(patient: dict, raw: dict, reference: float | None) -> Finding:
    avg = float(raw["weighted_average"])
    compared = "unknown" if reference is None else ("above" if avg > reference else "not above")
    codes = [w.get("code") for w in raw.get("warnings") or [] if isinstance(w, dict)]
    llm = {
        "status": "ok",
        "result": "one-year breast-cancer risk estimated from clinical risk factors",
        "one_year_risk": f"{avg * 100:.2f}%",
        "age": patient.get("age"),
        "same_age_reference": None if reference is None else f"{reference * 100:.2f}%",
        "compared_with_same_age_reference": compared,
        "recorded": {label(f): value_text(f, patient[f]) for f in PATIENT_FIELDS if f != "age" and patient.get(f) is not None},
        "not_recorded": [label(f) for f in _ASK_FOR if patient.get(f) is None],
        "notes": [_NOTES[c][0] for c in codes if c in _NOTES],
        "limits": "Estimated from risk factors only; it does not look at any image and is not a diagnosis.",
    }
    models = {k: raw[k] for k in ("logistic_regression", "gradient_boosting") if k in raw}
    ui = {"tool": "clinical_risk", "status": "completed",
          "data": {"risk_1y": round(avg * 100, 4), "weighted_average": avg, "models": models, "inputs": patient,
                   "age_reference": reference, "notes": [_NOTES[c][0] for c in codes if c in _NOTES]}}
    return Finding(llm, ui)


# ------------------------------------------------------------------------------------------------ mammogram
def mammogram(raw: dict) -> Finding:
    above = bool(raw["decision"])
    marked = raw.get("box_normalized") is not None
    notes = []
    if raw.get("roi_source") not in (None, "yolox", "yolo", "crop"):
        notes.append("The breast outline was found only approximately; check that the image is a full, clear mammogram.")
    llm = {
        "status": "ok",
        "result": "mammogram image analysis",
        "compared_with_alert_threshold": "above" if above else "below",
        "score": f"{float(raw['probability']):.3f}",
        "alert_threshold": f"{float(raw['threshold']):.4f}",
        "threshold_setting": _SETTING.get(raw.get("threshold_name"), "standard"),
        "area_marked_on_image": marked,
        "notes": notes,
        "limits": ("An image score, not a diagnosis. A marked area shows where the analysis focused; "
                   "it is not a confirmed lesion. An area is marked only when the score is above the threshold."),
    }
    data = {k: raw.get(k) for k in ("probability", "decision", "threshold", "threshold_name", "box", "box_normalized",
                                    "image_size", "preview", "thresholds", "disclaimer")}
    return Finding(llm, {"tool": "mammography", "status": "completed", "data": data})


def error(message: str, missing: list[str] | None = None, instruction: str = "") -> Finding:
    """message is shown to people (also in the fixed report); instruction is for the assistant only."""
    llm = {"status": "error", "error": message}
    if missing:
        llm["missing"] = missing
    if instruction:
        llm["instruction"] = instruction
    return Finding(llm, None)


# ------------------------------------------------------------------------------------------------ status
STATUS = {
    "above": ("Above the line: needs the doctor's review.", "فوق خط التنبيه: تحتاج مراجعة الطبيب."),
    "near": ("Near the line.", "قريبة من خط التنبيه."),
    "below": ("Below the line.", "تحت خط التنبيه."),
    "none": ("No results yet.", "لا توجد نتائج بعد."),
}


def status(facts: dict) -> dict:
    """facts: the latest successful finding per operation ({"clinical": llm, "mammogram": llm}). Same rules as the UI."""
    c, m = facts.get("clinical"), facts.get("mammogram")
    if m and m.get("compared_with_alert_threshold") == "above":
        level = "above"
    elif c and c.get("compared_with_same_age_reference") == "above":
        level = "near"
    elif c or m:
        level = "below"
    else:
        level = "none"
    en, ar = STATUS[level]
    return {"level": level, "en": en, "ar": ar}


# ------------------------------------------------------------------------------------------------ written report
def report(facts: dict, lang: str = "en") -> str:
    """A short, complete report built without the LLM (same facts, fixed wording)."""
    ar = lang == "ar"
    st = status(facts)
    lines = [st["ar"] if ar else st["en"]]
    c, m = facts.get("clinical"), facts.get("mammogram")
    if c:
        risk = c["one_year_risk"]
        ref = c.get("same_age_reference")
        cmp_ = c.get("compared_with_same_age_reference")
        if ref is None:
            lines.append(f"- الخطر المقدّر خلال سنة: {risk}." if ar else f"- Estimated one-year risk: {risk}.")
        elif ar:
            lines.append(f"- الخطر المقدّر خلال سنة: {risk}، {'أعلى من' if cmp_ == 'above' else 'ليس أعلى من'} المرجع لنفس العمر ({ref}).")
        else:
            lines.append(f"- Estimated one-year risk: {risk}, {'above' if cmp_ == 'above' else 'not above'} the reference for her age ({ref}).")
        if c.get("not_recorded"):
            missing = [label(f, lang) for f in _ASK_FOR if label(f) in c["not_recorded"]]
            lines.append(("- غير مسجل: " if ar else "- Not recorded: ") + ("، " if ar else ", ").join(missing) + ".")
        for n in c.get("notes", []):
            lines.append("- " + (_ar_note(n) if ar else n))
    if m:
        above = m["compared_with_alert_threshold"] == "above"
        if ar:
            lines.append(f"- الماموجرام: {'فوق' if above else 'تحت'} حد التنبيه (الدرجة {m['score']}، الحد {m['alert_threshold']})."
                         + (" المنطقة التي ركّز عليها التحليل محددة على الصورة." if m.get("area_marked_on_image") else ""))
        else:
            lines.append(f"- Mammogram: {'above' if above else 'below'} the alert threshold (score {m['score']}, threshold {m['alert_threshold']})."
                         + (" The area the analysis focused on is marked on the image." if m.get("area_marked_on_image") else ""))
    if c and not m:
        lines.append("- لم يتم تحليل ماموجرام بعد." if ar else "- No mammogram has been analysed yet.")
    if m and not c:
        lines.append("- لم تُدخل البيانات السريرية بعد." if ar else "- No clinical data has been entered yet.")
    lines.append(DISCLAIMER[1] if ar else DISCLAIMER[0])
    return "\n".join(lines)


def _ar_note(en: str) -> str:
    for a, b in _NOTES.values():
        if a == en:
            return b
    return en
