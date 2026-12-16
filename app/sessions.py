"""Per-patient state (one session per patient id). The latest results of each patient are saved to a file, so a
restart does not make the assistant forget them (it would otherwise say "nothing recorded" about a patient whose
results are on the screen). The conversation itself stays in memory; the UI keeps its own copy."""
from __future__ import annotations

import json
import os
import re
import threading
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

_AR = re.compile(r"[؀-ۿ]")
_LAT = re.compile(r"[A-Za-z]")


def detect_lang(text: str, default: str = "en") -> str:
    ar, lat = len(_AR.findall(text or "")), len(_LAT.findall(text or ""))
    if ar == 0 and lat == 0:
        return default
    return "ar" if ar >= lat else "en"


@dataclass
class Session:
    id: str
    lang: str = "en"
    history: list[dict] = field(default_factory=list)          # {"role": "user"|"assistant", "content": str}
    last_results: dict = field(default_factory=dict)           # latest LLM-facing payload per operation (for follow-ups)
    lock: threading.Lock = field(default_factory=threading.Lock)


class SessionStore:
    def __init__(self, max_sessions: int = 500, path: Path | None = None):
        self._s: OrderedDict[str, Session] = OrderedDict()
        self._max, self._lock, self._path = max_sessions, threading.Lock(), path
        self._load()

    def get(self, sid: str | None) -> Session:
        with self._lock:
            sid = (sid or "").strip()[:64] or uuid.uuid4().hex
            s = self._s.get(sid)
            if s is None:
                s = self._s[sid] = Session(sid)
                while len(self._s) > self._max:
                    self._s.popitem(last=False)
            self._s.move_to_end(sid)
            return s

    def put(self, sid: str, last_results: dict) -> None:
        """Start a record over with these results (used by the demo day)."""
        with self._lock:
            self._s[sid] = Session(sid, last_results=dict(last_results))
            self._s.move_to_end(sid)

    def remove(self, *sids: str) -> int:
        """Forget patients completely: results, conversation and the saved copy. Returns how many were known."""
        with self._lock:
            n = sum(self._s.pop((sid or "").strip()[:64], None) is not None for sid in sids)
        if n:
            self.save()
        return n

    # ------------------------------------------------------------------ the saved record
    def _load(self) -> None:
        if not self._path:
            return
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
        except (FileNotFoundError, ValueError):
            return
        for sid, item in list(data.get("patients", {}).items())[-self._max:]:
            if isinstance(item, dict) and isinstance(item.get("last_results"), dict):
                self._s[sid] = Session(sid, lang=item.get("lang", "en"), last_results=item["last_results"])

    def save(self) -> None:
        """Write every patient's latest results (not the conversation). Called after each turn."""
        if not self._path:
            return
        with self._lock:
            data = {"patients": {sid: {"lang": s.lang, "last_results": s.last_results}
                                 for sid, s in self._s.items() if s.last_results}}
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        try:
            os.chmod(tmp, 0o600)
        except OSError:
            pass
        tmp.replace(self._path)
