"""Run a few real conversations against Groq (with canned tool results) and flag words the answers must not use.

    python scripts/prompt_check.py            # needs GROQ_API_KEY in .env; no model services needed (MOCK_TOOLS)

Read the printed answers yourself too: the checks catch forbidden words, not tone.
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["MOCK_TOOLS"] = "1"

from fastapi.testclient import TestClient  # noqa: E402

from app.config import Settings  # noqa: E402
from app.main import create_app  # noqa: E402
from app.schemas import LABELS  # noqa: E402

FORBIDDEN = r"(?i)\b(logistic|gradient boosting|model|algorithm|machine learning|calibrat\w*|auc|sensitivity|specificity|" \
            r"ppv|prevalence|dataset|training|validation|json|api|tumou?r|lesion|mass|malignan\w*|suspicious|reassuring|" \
            r"worrying|normal|abnormal|biopsy|referral|refer|referred|recommend\w*)\b|موديل|نموذج|خوارزمية|ورم|خبيث|مطمئن|مقلق|خزعة|أنصح|ننصح"
FORM = {"age": 52, "bmi": None, "has_given_birth": True, "age_at_first_birth": 27, "is_postmenopausal": False,
        "menopause_type": None, "currently_on_hrt": None, "first_degree_relatives_with_breast_cancer": "1",
        "breast_density": "heterogeneously dense", "prior_breast_procedure": None, "last_mammogram_result": None}
SCENARIOS = [
    ("form only, English", {"sessionId": "en1", "message": "", "clinical": json.dumps(FORM)}, None),
    ("image, same patient", {"sessionId": "en1", "message": ""}, ("scan.png", b"x", "image/png")),
    ("what should I do?", {"sessionId": "en1", "message": "Should I send her for a biopsy?"}, None),
    ("how accurate is it?", {"sessionId": "en1", "message": "How accurate is this?"}, None),
    ("Arabic form", {"sessionId": "ar1", "message": "", "language": "ar", "clinical": json.dumps(FORM)}, None),
    ("Arabic follow-up", {"sessionId": "ar1", "message": "إيه الناقص في ملفها؟"}, None),
    ("typed details, no age", {"sessionId": "t1", "message": "Patient has dense breasts and her mother had breast cancer"}, None),
]


def main() -> int:
    s = Settings.load()
    shell_key = os.environ.get("GROQ_API_KEY", "").strip()
    if shell_key:                                   # for this check, a key set in the shell wins over .env
        s = Settings(**{**s.__dict__, "groq_api_key": shell_key, "key_source": "environment"})
    print(f"Using the GROQ_API_KEY from {s.key_source or 'nowhere'}.")
    if not s.groq_api_key:
        print("GROQ_API_KEY is not set (.env).")
        return 2
    c = TestClient(create_app(Settings(**{**s.__dict__, "mock_tools": True})))
    bad = 0
    for title, data, image in SCENARIOS:
        r = c.post("/api/chat", data=data, files={"image": image} if image else None).json()
        missing_line = re.compile(r"(?im)^.*(not recorded|missing|غير مسجل|لم يُ?سجَّ?ل).*$")
        checked = missing_line.sub("", r["text"])          # naming a missing risk factor (e.g. a previous biopsy) is fine
        for en, ar in LABELS.values():
            checked = checked.replace(en, "").replace(ar, "")
        hits = sorted({m.group(0) for m in re.finditer(FORBIDDEN, checked)})
        bad += bool(hits)
        print(f"\n=== {title}  [status: {r['status']['level']}]" + (f"  error={r['error']}" if r.get("error") else ""))
        print(r["text"])
        latin_in_ar = r.get("language") == "ar" and len(re.findall(r"[A-Za-z]{4,}", r["text"].replace("BI-RADS", ""))) > 2
        bad += latin_in_ar and not hits
        print(f"--> words: {len(r['text'].split())}" + (f"   FORBIDDEN: {hits}" if hits else "")
              + ("   ENGLISH IN AN ARABIC REPLY" if latin_in_ar else "") + ("   ok" if not hits and not latin_in_ar else ""))
    print(f"\n{bad} of {len(SCENARIOS)} answers have a problem.")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
