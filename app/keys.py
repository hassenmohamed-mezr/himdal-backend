"""Groq keys: up to 10 added from the settings screen, plus the one in .env. When a key reaches its limit the next
ready key is used at once; a key Groq rejects is set aside.

Keys added from the screen are saved in data/groq_keys.json next to the backend (git-ignored), readable by anyone who
can read that folder. The full key never leaves the backend: the screen only sees the last four characters.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

MAX_KEYS = 10
_KEY_RE = re.compile(r"^gsk_[A-Za-z0-9]{20,100}$")


@dataclass
class Key:
    id: str
    secret: str
    source: str                      # "settings" | ".env"
    added: float = field(default_factory=time.time)
    rejected: bool = False           # Groq answered 401/403
    resting_until: float = 0.0       # rate-limited until this time
    last_error: str = ""
    uses: int = 0

    def state(self, now: float) -> str:
        if self.rejected:
            return "rejected"
        if self.resting_until > now:
            return "resting"
        return "ready"

    def public(self, now: float) -> dict:
        return {"id": self.id, "ending": self.secret[-4:], "source": self.source, "state": self.state(now),
                "resting_seconds": max(0, round(self.resting_until - now)) if self.state(now) == "resting" else 0,
                "uses": self.uses, "last_error": self.last_error, "added": self.added}


class KeyError_(ValueError):
    """A key could not be added or removed; the message is shown on the screen."""


class KeyPool:
    def __init__(self, path: Path, env_key: str = ""):
        self.path = path
        self._lock = threading.Lock()
        self._keys: list[Key] = []
        self._current: str | None = None
        self._load()
        if env_key and not any(k.secret == env_key for k in self._keys):
            self._keys.append(Key(id="env", secret=env_key, source=".env"))

    # ------------------------------------------------------------------ persistence (screen-added keys only)
    def _load(self) -> None:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            for item in data.get("keys", [])[:MAX_KEYS]:
                if _KEY_RE.match(item.get("secret", "")):
                    self._keys.append(Key(id=item["id"], secret=item["secret"], source="settings", added=item.get("added", time.time())))
        except (FileNotFoundError, ValueError, KeyError, TypeError, AttributeError):
            pass

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        data = {"keys": [{"id": k.id, "secret": k.secret, "added": k.added} for k in self._keys if k.source == "settings"]}
        tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
        try:
            os.chmod(tmp, 0o600)
        except OSError:
            pass
        tmp.replace(self.path)

    # ------------------------------------------------------------------ managed from the screen
    def list(self) -> dict:
        now = time.time()
        with self._lock:
            return {"keys": [k.public(now) for k in self._keys], "max": MAX_KEYS,
                    "count": sum(k.source == "settings" for k in self._keys), "current": self._current}

    def add(self, secret: str) -> Key:
        secret = (secret or "").strip()
        if not _KEY_RE.match(secret):
            raise KeyError_("This does not look like a Groq key (it starts with gsk_).")
        with self._lock:
            if any(k.secret == secret for k in self._keys):
                raise KeyError_("This key is already in the list.")
            if sum(k.source == "settings" for k in self._keys) >= MAX_KEYS:
                raise KeyError_(f"The list is full ({MAX_KEYS} keys). Remove one first.")
            key = Key(id=uuid.uuid4().hex[:12], secret=secret, source="settings")
            env = [k for k in self._keys if k.source == ".env"]
            self._keys = [k for k in self._keys if k.source == "settings"] + [key] + env    # .env key stays last
            self._save()
            return key

    def remove(self, key_id: str) -> None:
        with self._lock:
            k = next((k for k in self._keys if k.id == key_id), None)
            if k is None:
                raise KeyError_("No such key.")
            if k.source == ".env":
                raise KeyError_("This key comes from the .env file; remove it there.")
            self._keys.remove(k)
            if self._current == key_id:
                self._current = None
            self._save()

    # ------------------------------------------------------------------ used by the Groq client
    def usable(self) -> bool:
        with self._lock:
            return any(not k.rejected for k in self._keys)

    def any_keys(self) -> bool:
        with self._lock:
            return bool(self._keys)

    def pick(self) -> Key | None:
        """The key in use if it is ready, else the next ready key in list order. None: no key is ready now."""
        now = time.time()
        with self._lock:
            ready = [k for k in self._keys if k.state(now) == "ready"]
            if not ready:
                return None
            cur = next((k for k in ready if k.id == self._current), None)
            k = cur or ready[0]
            self._current = k.id
            return k

    def wait_seconds(self) -> float | None:
        """Seconds until the first resting key is ready again; None if no key will become ready."""
        now = time.time()
        with self._lock:
            rest = [k.resting_until - now for k in self._keys if not k.rejected and k.resting_until > now]
            return max(0.0, min(rest)) if rest else None

    def wake_soonest(self) -> None:
        """After waiting out the shortest rest: make that key ready (the clock may not have moved in tests)."""
        with self._lock:
            rest = [k for k in self._keys if not k.rejected and k.resting_until > 0]
            if rest:
                min(rest, key=lambda k: k.resting_until).resting_until = 0.0

    def ok(self, key: Key) -> None:
        with self._lock:
            key.uses += 1
            key.last_error = ""

    def rate_limited(self, key: Key, seconds: float, why: str = "") -> None:
        with self._lock:
            key.resting_until = time.time() + max(seconds, 1.0)
            key.last_error = why or "limit reached"
            if self._current == key.id:
                self._current = None

    def rejected(self, key: Key, why: str = "") -> None:
        with self._lock:
            key.rejected = True
            key.last_error = why or "rejected by Groq"
            if self._current == key.id:
                self._current = None

