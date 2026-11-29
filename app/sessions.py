"""In-memory conversation state (per sessionId). Restarting the backend clears it; the UI keeps its own chat log."""
from __future__ import annotations

import re
import threading
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field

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
    def __init__(self, max_sessions: int = 500):
        self._s: OrderedDict[str, Session] = OrderedDict()
        self._max, self._lock = max_sessions, threading.Lock()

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
