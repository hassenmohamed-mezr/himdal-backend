"""HTTP clients for the two model services. They return the services' raw JSON or raise ServiceError.

    clinical risk  -> RISK_URL  POST /api/risk/predict   (BCSC_Risk_Estimation)
    mammography    -> MAMMO_URL POST /api/mammo/analyze  (mammogram-cancer-classifier)

Each model runs in its own process (different package versions). With MOCK_TOOLS=1 canned results are returned.
"""
from __future__ import annotations

import json

import httpx

from .config import Settings


class ServiceError(Exception):
    """A service could not give a result. `message` is safe to show (no internals)."""
    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


def _detail(r: httpx.Response) -> str:
    try:
        d = r.json().get("detail", "")
        return d if isinstance(d, str) and d else json.dumps(d)[:300]
    except Exception:  # noqa: BLE001 - any non-JSON body
        return f"the service answered with HTTP {r.status_code}"


def _post(http: httpx.Client, url: str, what: str, **kw) -> dict:
    try:
        r = http.post(url, **kw)
    except httpx.TimeoutException as e:
        raise ServiceError(f"the {what} took too long; try again") from e
    except httpx.HTTPError as e:
        raise ServiceError(f"the {what} service is not running or not reachable") from e
    if r.status_code >= 400:
        raise ServiceError(_detail(r))
    try:
        return r.json()
    except ValueError as e:
        raise ServiceError(f"the {what} service sent an unreadable answer") from e


MOCK_RISK = {"logistic_regression": 0.0065, "gradient_boosting": 0.0073, "mlp": 0.0067, "random_forest": 0.0049,
             "weighted_average": 0.0064, "warnings": []}
MOCK_REFERENCE = 0.0050
MOCK_MAMMO = {
    "probability": 0.0312, "logit": -1.2, "decision": True, "threshold": 0.014377214928406408, "threshold_name": "balanced",
    "box": [1200.0, 800.0, 1700.0, 1500.0], "box_normalized": [0.48, 0.30, 0.70, 0.56], "image_size": [2500, 3000],
    "roi_source": "yolox", "roi_conf": 0.9,
    "preview": "data:image/gif;base64,R0lGODlhAQABAAAAACH5BAEKAAEALAAAAAABAAEAAAICTAEAOw==",
    "thresholds": {"high_sensitivity": 0.0081, "balanced": 0.0144, "high_specificity": 0.0543},
    "disclaimer": "Mock result (MOCK_TOOLS=1).",
}


class RiskService:
    def __init__(self, s: Settings, http: httpx.Client):
        self.s, self.http = s, http

    def predict(self, patient: dict) -> dict:
        if self.s.mock_tools:
            return dict(MOCK_RISK)
        raw = _post(self.http, f"{self.s.risk_url}/api/risk/predict", "risk estimate", json=patient)
        if not isinstance(raw.get("weighted_average"), (int, float)):
            raise ServiceError("the risk estimate service sent an incomplete answer")
        return raw

    def age_reference(self, patient: dict, estimate: float) -> float | None:
        """Risk for the same age with every other factor unknown. Optional: None on any failure."""
        if all(v is None for k, v in patient.items() if k != "age"):
            return estimate                                    # only age was given: the estimate IS the reference
        if self.s.mock_tools:
            return MOCK_REFERENCE
        try:
            raw = self.predict({k: (v if k == "age" else None) for k, v in patient.items()})
            return float(raw["weighted_average"])
        except (ServiceError, KeyError, TypeError, ValueError):
            return None


class MammoService:
    def __init__(self, s: Settings, http: httpx.Client):
        self.s, self.http = s, http

    def analyze(self, filename: str, blob: bytes, decision: str | None) -> dict:
        if self.s.mock_tools:
            return MOCK_MAMMO | {"threshold_name": decision or "balanced"}
        raw = _post(self.http, f"{self.s.mammo_url}/api/mammo/analyze", "mammogram analysis",
                    files={"file": (filename, blob)}, data={"decision": decision} if decision else {})
        for k in ("probability", "threshold", "decision"):
            if k not in raw:
                raise ServiceError("the mammogram analysis service sent an incomplete answer")
        return raw


def reachable(s: Settings, http: httpx.Client) -> dict[str, bool]:
    out = {}
    for key, url in (("clinical_risk", s.risk_url), ("mammography", s.mammo_url)):
        if s.mock_tools:
            out[key] = True
            continue
        try:
            out[key] = http.get(f"{url}/api/health", timeout=2.0).status_code == 200
        except httpx.HTTPError:
            out[key] = False
    return out
