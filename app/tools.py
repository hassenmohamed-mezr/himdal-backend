"""The two HIMDAL operations: their definitions for the LLM and their adapters.

Each operation runs in its own service (so the heavy models and their different package versions stay isolated):
    estimate_clinical_risk -> RISK_URL  POST /api/risk/predict   (bcsc-clinical-risk-research, api/risk_api.py)
    analyze_mammogram      -> MAMMO_URL POST /api/mammo/analyze  (mammogram-cancer-classifier, api/mammo_api.py)

`Toolbox.run()` returns (payload for the LLM, result for the UI). The LLM never sees images or base64, and when a clinical
form is attached its values are used verbatim (the LLM's arguments are ignored), so the model cannot alter patient data.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Literal

import httpx
from pydantic import BaseModel, ConfigDict, ValidationError

from .config import Settings

PATIENT_FIELDS = (
    "age", "bmi", "has_given_birth", "age_at_first_birth", "is_postmenopausal", "menopause_type", "currently_on_hrt",
    "first_degree_relatives_with_breast_cancer", "breast_density", "prior_breast_procedure", "last_mammogram_result",
)
# Models whose probabilities are shown and explained. The risk service still returns "mlp" and
# "random_forest", but they carry weight 0 in its weighted_average and are not reported.
MODEL_LABELS = {"logistic_regression": "Logistic Regression", "gradient_boosting": "Gradient Boosting"}


class Patient(BaseModel):
    """The 11 clinical inputs. Every field may be null (= unknown); values are validated again by the risk service."""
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
    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------------------------------- definitions for the LLM
TOOL_SPECS: list[dict] = [
    {"type": "function", "function": {
        "name": "estimate_clinical_risk",
        "description": (
            "HIMDAL clinical risk operation. Estimates a patient's ONE-YEAR breast-cancer risk (as a percentage) from clinical "
            "risk factors: the weighted average of 2 models (Logistic Regression and Gradient Boosting) trained on "
            "the BCSC risk dataset. It does NOT use any image.\n"
            "CALL IT WHEN: (a) a clinical form was submitted with this message (see SESSION CONTEXT) - then call it with EMPTY "
            "arguments {} because the system fills every field from the form; or (b) the doctor wrote the patient's clinical "
            "details in the message - then pass ONLY the values the doctor explicitly stated.\n"
            "DO NOT CALL IT: for image questions; to answer questions about earlier results; when age is not known. "
            "Never guess, infer or default a value: omit any field the doctor did not state (unknown = omit).\n"
            "Rules: age is required, integer 35-84. menopause_type and currently_on_hrt may only be given when is_postmenopausal is true. "
            "age_at_first_birth may only be given when has_given_birth is true and must not exceed age."),
        "parameters": {"type": "object", "additionalProperties": False, "properties": {
            "age": {"type": "integer", "description": "Age in years (35-84)."},
            "bmi": {"type": "number", "description": "Body-mass index in kg/m2 (>= 10)."},
            "has_given_birth": {"type": "boolean", "description": "Has the patient ever given birth."},
            "age_at_first_birth": {"type": "integer", "description": "Age in years at first birth. Only if has_given_birth is true."},
            "is_postmenopausal": {"type": "boolean", "description": "True if postmenopausal, false if pre- or peri-menopausal."},
            "menopause_type": {"type": "string", "enum": ["natural", "surgical"], "description": "Only if is_postmenopausal is true."},
            "currently_on_hrt": {"type": "boolean", "description": "Currently on hormone replacement therapy. Only if is_postmenopausal is true."},
            "first_degree_relatives_with_breast_cancer": {"type": "string", "enum": ["0", "1", "2+"],
                                                          "description": "Number of first-degree relatives (mother, sister, daughter) with breast cancer."},
            "breast_density": {"type": "string", "enum": ["almost entirely fat", "scattered fibroglandular", "heterogeneously dense", "extremely dense"],
                               "description": "BI-RADS density: A=almost entirely fat, B=scattered fibroglandular, C=heterogeneously dense, D=extremely dense."},
            "prior_breast_procedure": {"type": "boolean", "description": "Any previous breast procedure such as a biopsy."},
            "last_mammogram_result": {"type": "string", "enum": ["negative", "false positive"], "description": "Result of the last previous mammogram."},
        }, "required": []}}},
    {"type": "function", "function": {
        "name": "analyze_mammogram",
        "description": (
            "HIMDAL mammogram operation. Analyzes the ONE mammogram image (DICOM, PNG or JPG) attached to this message: finds the breast, "
            "orients it, and returns (1) a calibrated model score between 0 and 1, (2) whether that score is above or below a decision "
            "threshold, and (3) a rectangular model-attention region (where the network focused; NOT a verified lesion location).\n"
            "CALL IT ONLY WHEN: an image is attached to this message (see SESSION CONTEXT). It cannot analyze images that are only mentioned in text, "
            "and it takes no clinical data.\n"
            "DO NOT CALL IT: for clinical-form data; to answer questions about earlier results.\n"
            "The image itself is supplied by the system; you only choose the optional operating point."),
        "parameters": {"type": "object", "additionalProperties": False, "properties": {
            "decision": {"type": "string", "enum": ["high_sensitivity", "balanced", "high_specificity"],
                         "description": ("Operating point of the threshold. Leave unset (balanced) unless the doctor explicitly asks: "
                                         "'high_sensitivity' = fewer missed cases but more false alarms; 'high_specificity' = fewer false alarms but more missed cases.")}},
            "required": []}}},
]


# ---------------------------------------------------------------------------------------- inputs / outputs
@dataclass
class Attachments:
    clinical: dict | None = None                       # the form payload (already validated)
    image: tuple[str, bytes] | None = None             # (original filename, bytes)

    @property
    def any(self) -> bool:
        return self.clinical is not None or self.image is not None

    def note(self) -> str:
        parts = []
        if self.clinical is not None:
            parts.append("a clinical form was submitted")
        if self.image is not None:
            parts.append(f'a mammogram image is attached (file name: "{safe_filename(self.image[0])}")')
        return "; ".join(parts) if parts else "none"


@dataclass
class Outcome:
    llm: dict                                          # what the LLM may see (small, no images)
    ui: dict | None = None                             # {"tool","status","data"} for the chat card, None when it failed


def safe_filename(name: str, limit: int = 60) -> str:
    """File names are untrusted text that reaches the LLM: keep letters, digits and a few separators only."""
    return re.sub(r"[^\w.\- ]", "", name or "image", flags=re.UNICODE)[:limit] or "image"


def _pct(x: float, nd: int = 2) -> float:
    return round(float(x) * 100, nd)


# ---------------------------------------------------------------------------------------- the toolbox
class Toolbox:
    def __init__(self, settings: Settings, http: httpx.Client | None = None):
        self.s = settings
        self.http = http or httpx.Client(timeout=settings.tool_timeout_s)

    def run(self, name: str, args: dict, att: Attachments) -> Outcome:
        try:
            if name == "estimate_clinical_risk":
                return self._clinical(args, att)
            if name == "analyze_mammogram":
                return self._mammo(args, att)
            return Outcome({"status": "error", "error": f"unknown operation {name!r}"})
        except httpx.TimeoutException:
            return Outcome({"status": "error", "error": "the operation timed out; try again"})
        except httpx.HTTPError as e:
            return Outcome({"status": "error", "error": f"the operation service is unreachable ({type(e).__name__})"})

    # ---------------------------------------------------------------- clinical
    def _clinical(self, args: dict, att: Attachments) -> Outcome:
        source = att.clinical if att.clinical is not None else {k: v for k, v in (args or {}).items() if v is not None}
        try:
            patient = Patient.model_validate(source).model_dump()
        except ValidationError as e:
            first = e.errors()[0]
            return Outcome({"status": "error", "error": f"invalid value for {'.'.join(map(str, first['loc']))}: {first['msg']}"})
        if patient["age"] is None:
            return Outcome({"status": "error", "error": "age is required (35-84) and was not provided", "missing": ["age"]})

        if self.s.mock_tools:
            raw = {"logistic_regression": 0.0065, "gradient_boosting": 0.0073, "mlp": 0.0067, "random_forest": 0.0049, "weighted_average": 0.0064}
        else:
            r = self.http.post(f"{self.s.risk_url}/api/risk/predict", json=patient)
            if r.status_code >= 400:
                return Outcome({"status": "error", "error": _detail(r)})
            raw = r.json()
        models = {k: raw[k] for k in MODEL_LABELS}
        avg = raw["weighted_average"]
        used = {k: v for k, v in patient.items() if v is not None}
        reference = self._age_reference(patient, avg)
        llm = {
            "status": "ok",
            "operation": "one-year breast-cancer risk estimate (BCSC-based, average of Logistic Regression and Gradient Boosting)",
            "weighted_average_percent": _pct(avg),
            "models_percent": {MODEL_LABELS[k]: _pct(v) for k, v in models.items()},
            "inputs_used": used,
            "inputs_unknown": [k for k in PATIENT_FIELDS if patient[k] is None],
            "limits": "Estimate from clinical risk factors only. Not a diagnosis. Does not use the mammogram.",
        }
        if reference is not None:
            llm["age_reference_percent"] = _pct(reference)
            llm["age_reference_meaning"] = ("the same models' estimate for a woman of the same age with every other "
                                            "factor unknown; a reference point, not a population statistic")
        notes = [w.get("message", "") for w in raw.get("warnings") or [] if isinstance(w, dict)]
        if notes:                                       # how the service interpreted the inputs (additive, optional)
            llm["input_notes"] = notes
        ui = {"tool": "clinical_risk", "status": "completed",
              "data": {"risk_1y": _pct(avg, 4), "weighted_average": avg, "models": models, "inputs": patient,
                       "age_reference": reference}}
        return Outcome(llm, ui)

    def _age_reference(self, patient: dict, avg: float) -> float | None:
        """Risk for the same age with every other field unknown: the UI's 'typical for her age' mark.
        Optional: any failure returns None and the main result is unaffected."""
        if all(v is None for k, v in patient.items() if k != "age"):
            return avg                                  # only age was given: the estimate IS the reference
        if self.s.mock_tools:
            return 0.0050
        try:
            r = self.http.post(f"{self.s.risk_url}/api/risk/predict", json={k: (v if k == "age" else None) for k, v in patient.items()})
            return float(r.json()["weighted_average"]) if r.status_code < 400 else None
        except (httpx.HTTPError, KeyError, ValueError, TypeError):
            return None

    # ---------------------------------------------------------------- mammography
    def _mammo(self, args: dict, att: Attachments) -> Outcome:
        if att.image is None:
            return Outcome({"status": "error", "error": "no mammogram image is attached to this message", "missing": ["image"]})
        decision = (args or {}).get("decision")
        if decision not in (None, "high_sensitivity", "balanced", "high_specificity"):
            decision = None
        filename, blob = att.image

        if self.s.mock_tools:
            raw = _MOCK_MAMMO | {"threshold_name": decision or "balanced"}
        else:
            r = self.http.post(f"{self.s.mammo_url}/api/mammo/analyze", files={"file": (filename, blob)},
                               data={"decision": decision} if decision else {})
            if r.status_code >= 400:
                return Outcome({"status": "error", "error": _detail(r)})
            raw = r.json()

        name = raw["threshold_name"]
        op = (raw.get("model_metrics") or {}).get("test_operating_points", {}).get(name)
        validation: dict[str, Any] = {}
        m = raw.get("model_metrics") or {}
        if "test_auc_w" in m:
            validation["held_out_test_weighted_auc"] = m["test_auc_w"]
        if op:
            validation["at_this_threshold_on_held_out_test"] = {
                "sensitivity_percent": _pct(op["sens"], 1), "specificity_percent": _pct(op["spec"], 1),
                "ppv_percent_at_screening_prevalence": _pct(op["ppv_w"], 1)}
            if "screening_prevalence" in m:
                validation["assumed_screening_prevalence_percent"] = _pct(m["screening_prevalence"], 1)
        box = raw.get("box_normalized")
        llm = {
            "status": "ok",
            "operation": "mammogram analysis (breast-region detection, orientation normalisation, deep-learning classifier, Grad-CAM attention region)",
            "score_0_to_1": round(raw["probability"], 4),
            "threshold": round(raw["threshold"], 4),
            "threshold_name": name,
            "score_vs_threshold": "above" if raw["decision"] else "below",
            "model_attention_region_marked": box is not None,
            "breast_region_found_by": raw.get("roi_source"),
            "validation": validation,
            "limits": ("Model score, not a diagnosis. The marked rectangle is where the network focused (illustrative); it is not a verified lesion location. "
                       "Trained and validated on the RSNA dataset only; not validated on other populations or devices."),
        }
        data = {k: raw.get(k) for k in ("probability", "logit", "decision", "threshold", "threshold_name", "box", "box_normalized", "image_size",
                                        "roi_source", "roi_conf", "preview", "thresholds", "disclaimer")}
        return Outcome(llm, {"tool": "mammography", "status": "completed", "data": data})

    def reachable(self) -> dict[str, bool]:
        out = {}
        for key, url in (("clinical_risk", self.s.risk_url), ("mammography", self.s.mammo_url)):
            if self.s.mock_tools:
                out[key] = True
                continue
            try:
                out[key] = self.http.get(f"{url}/api/health", timeout=2.0).status_code == 200
            except httpx.HTTPError:
                out[key] = False
        return out


def _detail(r: httpx.Response) -> str:
    try:
        d = r.json().get("detail", r.text)
        return d if isinstance(d, str) else json.dumps(d)
    except Exception:  # noqa: BLE001
        return f"service returned HTTP {r.status_code}"


_MOCK_MAMMO = {
    "probability": 0.0312, "logit": -1.2, "decision": True, "threshold": 0.014377214928406408, "threshold_name": "balanced",
    "box": [1200.0, 800.0, 1700.0, 1500.0], "box_normalized": [0.48, 0.30, 0.70, 0.56], "image_size": [2500, 3000],
    "roi_source": "yolox", "roi_conf": 0.9,
    "preview": "data:image/gif;base64,R0lGODlhAQABAAAAACH5BAEKAAEALAAAAAABAAEAAAICTAEAOw==",
    "thresholds": {"high_sensitivity": 0.0081, "balanced": 0.0144, "high_specificity": 0.0543},
    "disclaimer": "Mock result (MOCK_TOOLS=1).",
    "model_metrics": {"test_auc_w": 0.7738, "screening_prevalence": 0.021,
                      "test_operating_points": {"high_sensitivity": {"sens": 0.88, "spec": 0.359, "ppv_w": 0.029},
                                                "balanced": {"sens": 0.691, "spec": 0.72, "ppv_w": 0.051},
                                                "high_specificity": {"sens": 0.497, "spec": 0.891, "ppv_w": 0.09}}},
}
