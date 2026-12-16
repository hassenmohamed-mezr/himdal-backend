"""The welcome music of the public pages, chosen by the signed-in team from the Music screen.

Saved next to the other data, never in git: data/music.json (titles, the chosen track, on/off, volume) and
data/music/<id>.mp3 or .ogg. The player itself is site/sound.js in the UI.
"""
from __future__ import annotations

import json
import os
import re
import threading
import uuid
from pathlib import Path

MAX_TRACKS = 20
MAX_BYTES = 15 * 2**20
MAX_VOLUME = 30                 # percent: background music, never loud
DEFAULT_VOLUME = 10
MAX_TITLE = 60
TYPES = {"mp3": "audio/mpeg", "ogg": "audio/ogg"}


class MusicError(ValueError):
    pass


def kind(data: bytes) -> str:
    """By content, not by file name."""
    if data[:3] == b"ID3" or (len(data) > 1 and data[0] == 0xFF and data[1] & 0xE0 == 0xE0 and data[1] & 0x06):
        return "mp3"
    if data[:4] == b"OggS":
        return "ogg"
    raise MusicError("The music must be an MP3 or OGG file.")


def clean_title(value) -> str:
    v = re.sub(r"\s+", " ", re.sub(r"[\x00-\x1f\x7f]", " ", str(value or ""))).strip()[:MAX_TITLE].strip()
    if not v:
        raise MusicError("Title is required.")
    return v


class MusicStore:
    def __init__(self, data_dir: Path):
        self.file, self.dir = data_dir / "music.json", data_dir / "music"
        self._lock = threading.Lock()
        self.state = {"enabled": True, "volume": DEFAULT_VOLUME, "current": None, "tracks": []}
        try:
            saved = json.loads(self.file.read_text(encoding="utf-8"))
            self.state.update({k: saved[k] for k in self.state if k in saved})
        except (OSError, ValueError, TypeError):
            pass

    def _save(self) -> None:
        self.file.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.file.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, self.file)

    def _find(self, tid: str) -> dict:
        for t in self.state["tracks"]:
            if t["id"] == tid:
                return t
        raise KeyError(tid)

    @staticmethod
    def _view(t: dict) -> dict:
        return {"id": t["id"], "title": t["title"], "seconds": t["seconds"], "url": f"/site-music/{t['id']}.{t['kind']}"}

    # -------------------------------------------------- reads
    def public(self) -> dict:
        """What a visitor's page needs: the chosen track, or nothing."""
        with self._lock:
            track = next((t for t in self.state["tracks"] if t["id"] == self.state["current"]), None)
            on = self.state["enabled"] and self.state["volume"] > 0 and track is not None
            return {"track": self._view(track) if on else None, "volume": self.state["volume"] / 100}

    def library(self) -> dict:
        with self._lock:
            return {**{k: self.state[k] for k in ("enabled", "volume", "current")}, "max_volume": MAX_VOLUME,
                    "tracks": [self._view(t) for t in self.state["tracks"]]}

    def path(self, name: str) -> tuple[Path, str] | None:
        m = re.fullmatch(r"([a-z0-9]{6,32})\.(mp3|ogg)", name or "")
        p = self.dir / name if m else None
        return (p, TYPES[m[2]]) if p is not None and p.is_file() else None

    # -------------------------------------------------- edits
    def add(self, title: str, data: bytes, seconds: float = 0) -> dict:
        if len(data) > MAX_BYTES:
            raise MusicError("The file is too large (at most 15 MB).")
        ext, title = kind(data), clean_title(title)
        with self._lock:
            if len(self.state["tracks"]) >= MAX_TRACKS:
                raise MusicError("The list is full (20 tracks). Remove one first.")
            tid = uuid.uuid4().hex[:12]
            self.dir.mkdir(parents=True, exist_ok=True)
            (self.dir / f"{tid}.{ext}").write_bytes(data)
            self.state["tracks"].append({"id": tid, "title": title, "kind": ext, "seconds": max(0, min(int(seconds), 36000))})
            self.state["current"] = self.state["current"] or tid
            self._save()
        return self.library()

    def rename(self, tid: str, title: str) -> dict:
        title = clean_title(title)
        with self._lock:
            self._find(tid)["title"] = title
            self._save()
        return self.library()

    def remove(self, tid: str) -> dict:
        with self._lock:
            t = self._find(tid)
            self.state["tracks"].remove(t)
            if self.state["current"] == tid:
                self.state["current"] = self.state["tracks"][0]["id"] if self.state["tracks"] else None
            self._save()
            try:
                (self.dir / f"{tid}.{t['kind']}").unlink(missing_ok=True)
            except OSError:
                pass                                            # being played right now (Windows): it is off the list anyway
        return self.library()

    def settings(self, changes: dict) -> dict:
        with self._lock:
            new = {}
            if "current" in changes:
                new["current"] = self._find(str(changes["current"]))["id"]
            if "enabled" in changes:
                new["enabled"] = changes["enabled"] is True
            if "volume" in changes:
                v = changes["volume"]
                if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 <= v <= MAX_VOLUME:
                    raise MusicError("Volume must be between 0 and 30.")
                new["volume"] = round(v)
            self.state.update(new)
            self._save()
        return self.library()
