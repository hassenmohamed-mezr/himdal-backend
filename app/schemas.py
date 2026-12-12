"""Patient data: the 11 clinical inputs, how they are validated, and how they are named for people."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict

PATIENT_FIELDS = (
    "age", "bmi", "has_given_birth", "age_at_first_birth", "is_postmenopausal", "menopause_type", "currently_on_hrt",
    "first_degree_relatives_with_breast_cancer", "breast_density", "prior_breast_procedure", "last_mammogram_result",
)


class Patient(BaseModel):
    """Every field may be null (= unknown). The risk service validates the values again."""
    model_config = ConfigDict(extra="ignore")
    age: int | None = None
    bmi: float | None = None
    has_given_birth: bool | None = None
    age_at_first_birth: int | None = None
    is_postmenopausal: bool | None = None
    menopause_type: Literal["natural", "surgical"] | None = None
    currently_on_hrt: bool | None = None
    first_degree_relatives_with_breast_cancer: Literal["0", "1", "2+"] | None = None
    breast_density: Literal["almost entirely fat", "scattered fibroglandular", "heterogeneously dense", "extremely dense"] | None = None
    prior_breast_procedure: bool | None = None
    last_mammogram_result: Literal["negative", "false positive"] | None = None


class PatientStrict(Patient):
    """The clinical form: unknown keys are an error, not silently dropped."""
    model_config = ConfigDict(extra="forbid")


# ------------------------------------------------------------------ names a doctor or a secretary understands
LABELS = {   # field -> (English, Arabic)
    "age": ("age", "العمر"),
    "bmi": ("BMI", "مؤشر كتلة الجسم"),
    "has_given_birth": ("has given birth", "سبق لها الولادة"),
    "age_at_first_birth": ("age at first birth", "العمر عند أول ولادة"),
    "is_postmenopausal": ("menopause", "انقطاع الطمث"),
    "menopause_type": ("type of menopause", "نوع انقطاع الطمث"),
    "currently_on_hrt": ("hormone therapy", "العلاج الهرموني"),
    "first_degree_relatives_with_breast_cancer": ("mother, sister or daughter with breast cancer", "أم أو أخت أو ابنة مصابة بسرطان الثدي"),
    "breast_density": ("breast density", "كثافة الثدي"),
    "prior_breast_procedure": ("previous breast biopsy or procedure", "خزعة أو إجراء سابق بالثدي"),
    "last_mammogram_result": ("last mammogram result", "نتيجة آخر ماموجرام"),
}

_VALUES = {
    ("breast_density", "almost entirely fat"): ("A (almost entirely fatty)", "A (دهنية بالكامل تقريباً)"),
    ("breast_density", "scattered fibroglandular"): ("B (scattered fibroglandular)", "B (نسيج غدي متفرق)"),
    ("breast_density", "heterogeneously dense"): ("C (heterogeneously dense)", "C (كثيفة بشكل غير متجانس)"),
    ("breast_density", "extremely dense"): ("D (extremely dense)", "D (كثيفة جداً)"),
    ("first_degree_relatives_with_breast_cancer", "0"): ("none", "لا يوجد"),
    ("first_degree_relatives_with_breast_cancer", "1"): ("one", "واحدة"),
    ("first_degree_relatives_with_breast_cancer", "2+"): ("two or more", "اثنتان أو أكثر"),
    ("is_postmenopausal", True): ("postmenopausal", "بعد انقطاع الطمث"),
    ("is_postmenopausal", False): ("not postmenopausal", "قبل انقطاع الطمث"),
    ("menopause_type", "natural"): ("natural", "طبيعي"),
    ("menopause_type", "surgical"): ("surgical", "جراحي"),
    ("last_mammogram_result", "negative"): ("negative", "سلبية"),
    ("last_mammogram_result", "false positive"): ("false positive", "إيجابية كاذبة"),
}


def label(field: str, lang: str = "en") -> str:
    en, ar = LABELS[field]
    return ar if lang == "ar" else en


def value_text(field: str, value, lang: str = "en") -> str:
    if (field, value) in _VALUES:
        en, ar = _VALUES[(field, value)]
        return ar if lang == "ar" else en
    if isinstance(value, bool):
        return ("نعم" if value else "لا") if lang == "ar" else ("yes" if value else "no")
    return str(value)
