"""The project team shown on the public Contributors page, edited by the signed-in team from the Team screen.

Saved next to the other data: data/team.json (names, positions, order) and data/team/<id>.jpg (photos, already
cropped to 4:5 by the browser). On the first start, if there is no team.json yet, the team shipped with the UI
(UI_DIR/site/team/seed.json and its photos) is copied in.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import threading
import uuid
from pathlib import Path

MAX_MEMBERS = 30
MAX_PHOTO_BYTES = 3 * 2**20
MAX_TEXT = 60
DEFAULT_SLOTS = 7
_ID = re.compile(r"^[a-z0-9]{6,32}$")
_CTRL = re.compile(r"[\x00-\x1f\x7f]")


class TeamError(ValueError):
    pass


def clean_text(value: str, field: str, required: bool) -> str:
    v = _CTRL.sub("", str(value or "")).strip()
    v = re.sub(r"\s+", " ", v)
    if required and not v:
        raise TeamError(f"{field} is required.")
    if len(v) > MAX_TEXT:
        raise TeamError(f"{field} is too long (at most {MAX_TEXT} characters).")
    return v


def photo_kind(data: bytes) -> str:
    if data[:3] == b"\xff\xd8\xff":
        return "jpg"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "png"
    raise TeamError("The photo must be a JPEG or PNG image.")


class TeamStore:
    def __init__(self, data_dir: Path, seed_dir: Path | None = None):
        self.dir = data_dir
        self.file = data_dir / "team.json"
        self.photos = data_dir / "team"
        self._lock = threading.Lock()
        self.photos.mkdir(parents=True, exist_ok=True)
        if not self.file.exists() and seed_dir is not None and (seed_dir / "seed.json").is_file():
            self._import_seed(seed_dir)
        self.state = self._load()

    # -------------------------------------------------- storage
    def _load(self) -> dict:
        try:
            s = json.loads(self.file.read_text(encoding="utf-8"))
            s.setdefault("slots", DEFAULT_SLOTS)
            s.setdefault("members", [])
            return s
        except (OSError, ValueError):
            return {"slots": DEFAULT_SLOTS, "members": []}

    def _save(self) -> None:
        tmp = self.file.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, self.file)

    def _import_seed(self, seed_dir: Path) -> None:
        try:
            seed = json.loads((seed_dir / "seed.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        members = []
        for m in seed.get("members", [])[:MAX_MEMBERS]:
            mid = uuid.uuid4().hex[:12]
            photo = ""
            src = seed_dir / str(m.get("photo", ""))
            if m.get("photo") and src.is_file() and src.resolve().parent == seed_dir.resolve():
                ext = src.suffix.lower().lstrip(".")
                if ext in ("jpg", "jpeg", "png"):
                    photo = f"{mid}.{'jpg' if ext == 'jpeg' else ext}"
                    shutil.copyfile(src, self.photos / photo)
            members.append({"id": mid, "name": clean_text(m.get("name"), "Name", True),
                            "role": clean_text(m.get("role", ""), "Position", False), "photo": photo})
        self.state = {"slots": int(seed.get("slots", DEFAULT_SLOTS)), "members": members}
        self._save()

    # -------------------------------------------------- reads
    def public(self) -> dict:
        with self._lock:
            return {"slots": self.state["slots"],
                    "members": [{"id": m["id"], "name": m["name"], "role": m["role"],
                                 "photo": f"/team-photos/{m['photo']}" if m.get("photo") else ""}
                                for m in self.state["members"]]}

    def photo_path(self, name: str) -> Path | None:
        if not re.fullmatch(r"[a-z0-9]{6,32}\.(jpg|png)", name or ""):
            return None
        p = self.photos / name
        return p if p.is_file() else None

    # -------------------------------------------------- edits
    def _find(self, mid: str) -> dict:
        if not _ID.match(mid or ""):
            raise KeyError(mid)
        for m in self.state["members"]:
            if m["id"] == mid:
                return m
        raise KeyError(mid)

    def _store_photo(self, mid: str, data: bytes) -> str:
        if len(data) > MAX_PHOTO_BYTES:
            raise TeamError("The photo is too large (at most 3 MB).")
        ext = photo_kind(data)
        for old in self.photos.glob(f"{mid}.*"):
            old.unlink(missing_ok=True)
        name = f"{mid}.{ext}"
        (self.photos / name).write_bytes(data)
        return name

    def add(self, name: str, role: str, photo: bytes | None) -> dict:
        name, role = clean_text(name, "Name", True), clean_text(role, "Position", False)
        if photo:
            photo_kind(photo)
        with self._lock:
            if len(self.state["members"]) >= MAX_MEMBERS:
                raise TeamError(f"The team can have at most {MAX_MEMBERS} members.")
            mid = uuid.uuid4().hex[:12]
            m = {"id": mid, "name": name, "role": role, "photo": self._store_photo(mid, photo) if photo else ""}
            self.state["members"].append(m)
            self._save()
        return self.public()

    def update(self, mid: str, name: str, role: str, photo: bytes | None) -> dict:
        name, role = clean_text(name, "Name", True), clean_text(role, "Position", False)
        if photo:
            photo_kind(photo)
        with self._lock:
            m = self._find(mid)
            m["name"], m["role"] = name, role
            if photo:
                m["photo"] = self._store_photo(mid, photo)
            self._save()
        return self.public()

    def remove(self, mid: str) -> dict:
        with self._lock:
            m = self._find(mid)
            self.state["members"].remove(m)
            for f in self.photos.glob(f"{mid}.*"):
                f.unlink(missing_ok=True)
            self._save()
        return self.public()

    def reorder(self, ids: list[str]) -> dict:
        with self._lock:
            current = {m["id"]: m for m in self.state["members"]}
            if sorted(ids) != sorted(current):
                raise TeamError("The new order must list every member once.")
            self.state["members"] = [current[i] for i in ids]
            self._save()
        return self.public()

    def set_slots(self, slots: int) -> dict:
        if not 0 <= int(slots) <= MAX_MEMBERS:
            raise TeamError(f"Places must be between 0 and {MAX_MEMBERS}.")
        with self._lock:
            self.state["slots"] = int(slots)
            self._save()
        return self.public()
