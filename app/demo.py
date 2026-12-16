"""A ready clinic day for a demonstration: nine made-up patients from demo_day.json.

Their risks and scores were returned by the real services on the recorded date and are replayed here, so the screen
fills at once, without the models. The patients get ids "demo-1" ... "demo-9", which can never be a phone number, so
real records are not touched. The mammograms (RSNA research images, not redistributable) are read from data/demo/ on
this computer when they are there.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from . import findings
from .sessions import SessionStore

DAY = json.loads((Path(__file__).with_name("demo_day.json")).read_text(encoding="utf-8"))
_FILM = re.compile(r"^demo-\d{1,2}\.jpg$")
IDS = [p["id"] for p in DAY["patients"]]


def film_path(folder: Path, name: str) -> Path | None:
    if not _FILM.match(name or ""):
        return None
    p = folder / name
    return p if p.is_file() else None


def load(sessions: SessionStore, folder: Path) -> list[dict]:
    """Put the nine records in the store (replacing earlier copies) and return what the screen needs to draw them."""
    out = []
    for p in DAY["patients"]:
        c, m = p.get("clinical"), p.get("mammogram")
        facts: dict = {}
        messages = [{"role": "status", "text": "Demo patient: her name and details are made up. Results recorded from the real "
                                               f"models on {DAY['recorded']}."}]
        item: dict = {"id": p["id"], "name": p["name"], "clinical": None, "mammo": None, "film": None}
        if c:
            raw = {"weighted_average": c["risk"], "warnings": [{"code": w} for w in c["warnings"]]}
            facts["clinical"] = findings.clinical(c["inputs"], raw, c["reference"]).llm
            item["clinical"] = {"risk": c["risk"], "reference": c["reference"], "inputs": c["inputs"]}
            messages += [{"role": "user", "text": f"Clinical data entered (age {c['inputs']['age']})."},
                         {"role": "ai", "text": findings.report(facts)}]
        if m:
            above = m["score"] >= DAY["threshold"]
            raw = {"probability": m["score"], "decision": above, "threshold": DAY["threshold"], "threshold_name": "balanced",
                   "box_normalized": m["box"] if above else None}
            facts["mammogram"] = findings.mammogram(raw).llm
            item["mammo"] = {"probability": m["score"], "threshold": DAY["threshold"], "threshold_name": "balanced", "decision": above}
            if film_path(folder, p["id"] + ".jpg"):
                item["film"] = {"url": f"/api/demo/films/{p['id']}.jpg", "box": raw["box_normalized"]}
            messages += [{"role": "user", "text": "Mammogram uploaded: " + m["file"]},
                         {"role": "ai", "text": findings.report(facts)}]
        sessions.put(p["id"], facts)
        out.append({**item, "messages": messages})
    sessions.save()
    return out
