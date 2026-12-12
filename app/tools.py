"""The two operations as the LLM sees them (TOOL_SPECS) and how they run (Toolbox).

When a clinical form is attached its values are used verbatim and the LLM's arguments are ignored, so the LLM
cannot change patient data. The LLM never sees images, base64 or internal service fields.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import httpx
from pydantic import ValidationError

from . import findings
from .config import Settings
from .findings import Finding
from .schemas import Patient
from .services import MammoService, RiskService, ServiceError, reachable

CLINICAL, MAMMOGRAM = "estimate_clinical_risk", "analyze_mammogram"
RECORD_KEY = {CLINICAL: "clinical", MAMMOGRAM: "mammogram"}       # key in the patient record / status

_FIELDS = {
    "age": {"type": "integer", "description": "Age in years (35-84)."},
    "bmi": {"type": "number", "description": "Body-mass index, kg/m2."},
    "has_given_birth": {"type": "boolean", "description": "Has she ever given birth."},
    "age_at_first_birth": {"type": "integer", "description": "Age at first birth. Only if has_given_birth is true."},
    "is_postmenopausal": {"type": "boolean", "description": "True if postmenopausal, false if pre- or peri-menopausal."},
    "menopause_type": {"type": "string", "enum": ["natural", "surgical"], "description": "Only if is_postmenopausal is true."},
    "currently_on_hrt": {"type": "boolean", "description": "Currently on hormone therapy. Only if is_postmenopausal is true."},
    "first_degree_relatives_with_breast_cancer": {"type": "string", "enum": ["0", "1", "2+"],
                                                  "description": "Mother, sisters or daughters with breast cancer."},
    "breast_density": {"type": "string", "enum": ["almost entirely fat", "scattered fibroglandular", "heterogeneously dense", "extremely dense"],
                       "description": "BI-RADS density A, B, C, D, in this order."},
    "prior_breast_procedure": {"type": "boolean", "description": "Any previous breast biopsy or procedure."},
    "last_mammogram_result": {"type": "string", "enum": ["negative", "false positive"], "description": "Result of her last mammogram."},
}

TOOL_SPECS: list[dict] = [
    {"type": "function", "function": {
        "name": CLINICAL,
        "description": (
            "Estimates the patient's breast-cancer risk over the next year from her clinical risk factors, and compares it with "
            "the estimate for a woman of the same age when nothing else is known. It does not use images.\n"
            "Call it when a clinical form is attached to this message (call with {} - the system fills the form values), or "
            "when the message states her clinical details (pass ONLY the values stated; omit anything not stated).\n"
            "Do not call it to answer questions about earlier results, for images, or when the age is not known "
            "(ask for the age instead). Age must be 35-84. menopause_type and currently_on_hrt only when is_postmenopausal "
            "is true; age_at_first_birth only when has_given_birth is true."),
        "parameters": {"type": "object", "additionalProperties": False, "properties": _FIELDS, "required": []}}},
    {"type": "function", "function": {
        "name": MAMMOGRAM,
        "description": (
            "Analyses the one mammogram image (DICOM, PNG or JPG) attached to this message: says whether it is above or below "
            "the alert threshold and, only when above, marks the area the analysis focused on (not a confirmed lesion).\n"
            "Call it only when an image is attached to this message; it cannot open images that are only mentioned. "
            "Do not call it for clinical data or to answer questions about earlier results. The system supplies the image."),
        "parameters": {"type": "object", "additionalProperties": False, "properties": {
            "decision": {"type": "string", "enum": ["high_sensitivity", "balanced", "high_specificity"],
                         "description": "Threshold setting. Leave unset unless the doctor explicitly asks for a more sensitive "
                                        "(high_sensitivity) or more specific (high_specificity) setting."}},
            "required": []}}},
]


@dataclass
class Attachments:
    clinical: dict | None = None                       # the validated form
    image: tuple[str, bytes] | None = None             # (original file name, bytes)

    @property
    def any(self) -> bool:
        return self.clinical is not None or self.image is not None

    def note(self) -> str:
        parts = []
        if self.clinical is not None:
            parts.append("a clinical form")
        if self.image is not None:
            parts.append(f'a mammogram image (file name: "{safe_filename(self.image[0])}")')
        return " and ".join(parts) if parts else "nothing"


def safe_filename(name: str, limit: int = 60) -> str:
    """File names are untrusted text that reaches the LLM: letters, digits and a few separators only."""
    return re.sub(r"[^\w.\- ]", "", name or "image", flags=re.UNICODE)[:limit] or "image"


class Toolbox:
    def __init__(self, settings: Settings, http: httpx.Client | None = None):
        self.s = settings
        self.http = http or httpx.Client(timeout=settings.tool_timeout_s)
        self.risk = RiskService(settings, self.http)
        self.mammo = MammoService(settings, self.http)

    def run(self, name: str, args: dict, att: Attachments, record: dict | None = None) -> Finding:
        """record: this patient's saved results, used to stop typed details from overwriting her clinical data."""
        try:
            if name == CLINICAL:
                return self._clinical(args, att, (record or {}).get("clinical"))
            if name == MAMMOGRAM:
                return self._mammogram(args, att)
            return findings.error(f"unknown operation {name!r}")
        except ServiceError as e:
            return findings.error(e.message)

    def _clinical(self, args: dict, att: Attachments, saved: dict | None = None) -> Finding:
        source = att.clinical if att.clinical is not None else {k: v for k, v in (args or {}).items() if v is not None}
        try:
            patient = Patient.model_validate(source).model_dump()
        except ValidationError as e:
            first = e.errors()[0]
            return findings.error(f"invalid value for {'.'.join(map(str, first['loc']))}: {first['msg']}")
        if att.clinical is None and saved and patient["age"] is not None and patient["age"] != saved.get("age"):
            # details typed in the chat that do not match the open patient: almost always another woman. Her record
            # only changes through the clinical form.
            return findings.error(
                f"these details (age {patient['age']}) do not match the open patient's record (age {saved.get('age')}), "
                "so they were not applied. To update her record use Enter clinical data; for another woman, Add patient",
                instruction="Say exactly this in the reply language; do not estimate anything.")
        if patient["age"] is None:
            return findings.error("the age is required (35-84) and was not given", missing=["age"])
        if not 35 <= patient["age"] <= 84:                   # say it plainly: asking for "another age" would invite a false one
            return findings.error(f"the risk estimate covers ages 35 to 84 only, so it cannot be calculated for a "
                                  f"{patient['age']}-year-old", instruction="Not a missing value: do not ask for another age.")
        raw = self.risk.predict(patient)
        reference = self.risk.age_reference(patient, float(raw["weighted_average"]))
        return findings.clinical(patient, raw, reference)

    def _mammogram(self, args: dict, att: Attachments) -> Finding:
        if att.image is None:
            return findings.error("no mammogram image is attached to this message", missing=["image"])
        decision = (args or {}).get("decision")
        if decision not in ("high_sensitivity", "balanced", "high_specificity"):
            decision = None
        return findings.mammogram(self.mammo.analyze(att.image[0], att.image[1], decision))

    def reachable(self) -> dict[str, bool]:
        return reachable(self.s, self.http)
