"""Himdal backend. Run:  uvicorn app.main:app --port 8000

POST /api/chat   multipart: sessionId, message, clinical (JSON, optional), image (file, optional), language (ar|en, optional)
              -> {"sessionId", "text", "results": [{"tool","status","data"}], "status": {"level","en","ar"}, "language", "error"?}
GET  /api/health
GET/POST/DELETE /api/settings/keys   Groq keys (this computer only, unless SETTINGS_FROM_NETWORK=1)
"""
from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import Body, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError

from .agent import Agent
from .auth import BasicAuth
from .config import Settings, get_settings
from .keys import _KEY_RE as KEY_FORMAT, KeyError_, KeyPool
from .llm import GroqClient
from .schemas import PatientStrict
from .sessions import SessionStore
from .tools import Attachments, Toolbox

ALLOWED_IMAGE = {".dcm", ".dicom", ".png", ".jpg", ".jpeg"}


def create_app(settings: Settings | None = None, groq_http: httpx.Client | None = None, tools_http: httpx.Client | None = None) -> FastAPI:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("himdal").setLevel(logging.INFO)
    s = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if not pool.any_keys():
            print("WARNING: no Groq key yet. Add keys from Settings in the UI. Forms and images still give a written report.")
        yield

    app = FastAPI(title="Himdal backend", lifespan=lifespan)
    if s.auth_user or s.auth_hash:
        if not (s.auth_user and s.auth_hash.startswith("$2")):
            raise SystemExit("HIMDAL_AUTH_USER and HIMDAL_AUTH_HASH must both be set (the hash is bcrypt, starting with $2).")
        app.add_middleware(BasicAuth, user=s.auth_user, password_hash=s.auth_hash)   # outermost: runs before CORS and routes
    if s.cors_origins:
        app.add_middleware(CORSMiddleware, allow_origins=list(s.cors_origins), allow_methods=["GET", "POST", "DELETE"], allow_headers=["*"])
    toolbox = Toolbox(s, tools_http)
    pool = KeyPool(s.keys_path(), s.groq_api_key)
    groq = GroqClient(s, groq_http, pool)
    agent = Agent(s, groq, toolbox)
    sessions = SessionStore(path=s.patients_path())
    app.state.settings, app.state.agent, app.state.sessions, app.state.keys = s, agent, sessions, pool

    @app.get("/api/health")
    def health():
        return {"ok": True, "llm_key_configured": pool.usable(), "llm_keys": len(pool.list()["keys"]), "llm_model": s.groq_model,
                "mock_tools": s.mock_tools, "tools_reachable": toolbox.reachable()}

    # ------------------------------------------------------------------ Groq keys (settings screen)
    LOCAL = {"127.0.0.1", "::1", "localhost"}

    def only_here(request: Request) -> None:
        if not s.settings_from_network and (request.client is None or request.client.host not in LOCAL):
            raise HTTPException(403, "Keys can only be changed on the computer that runs Himdal.")

    @app.get("/api/settings/keys")
    def list_keys(request: Request):
        only_here(request)
        return pool.list()

    @app.post("/api/settings/keys")
    def add_key(request: Request, payload: dict = Body(...)):
        only_here(request)
        secret = str(payload.get("key", "")).strip()
        if not KEY_FORMAT.match(secret):                        # never send something that is not a key to Groq
            raise HTTPException(400, "This does not look like a Groq key (it starts with gsk_).")
        checked = True
        try:                                                    # ask Groq before saving: a wrong key is caught now, not mid-clinic
            r = groq.http.get(f"{s.groq_base_url}/models", headers={"Authorization": f"Bearer {secret}"}, timeout=10.0)
            if r.status_code == 401:
                raise HTTPException(400, "Groq rejected this key. Check that it was copied completely.")
            checked = r.status_code == 200
        except httpx.HTTPError:
            checked = False                                     # no internet now: save it, it is checked on first use
        try:
            key = pool.add(secret)
        except KeyError_ as e:
            raise HTTPException(400, str(e)) from e
        return {**pool.list(), "added": key.id, "checked": checked}

    @app.delete("/api/settings/keys/{key_id}")
    def remove_key(key_id: str, request: Request):
        only_here(request)
        try:
            pool.remove(key_id)
        except KeyError_ as e:
            raise HTTPException(400, str(e)) from e
        return pool.list()

    @app.post("/api/chat")
    def chat(sessionId: str = Form(""), message: str = Form(""), clinical: str | None = Form(None),
             language: str | None = Form(None), image: UploadFile | None = File(None)):
        if len(message) > s.max_message_chars:
            raise HTTPException(413, f"message too long (max {s.max_message_chars} characters)")
        att = Attachments()
        if clinical:
            try:
                att.clinical = PatientStrict.model_validate(json.loads(clinical)).model_dump()
            except (json.JSONDecodeError, ValidationError) as e:
                raise HTTPException(422, f"invalid clinical data: {str(e)[:300]}") from e
        if image is not None and image.filename:
            suffix = Path(image.filename).suffix.lower()
            if suffix not in ALLOWED_IMAGE:
                raise HTTPException(400, f"unsupported file type {suffix!r}; send .dcm, .png or .jpg")
            blob = image.file.read(s.max_image_mb * 2**20 + 1)
            if len(blob) > s.max_image_mb * 2**20:
                raise HTTPException(413, f"image too large (max {s.max_image_mb} MB)")
            if not blob:
                raise HTTPException(400, "the image file is empty")
            att.image = (image.filename, blob)
        session = sessions.get(sessionId)
        with session.lock:                                     # one turn at a time per patient
            res = agent.run(session, message, att, language)
        if res.results:
            sessions.save()                                    # a restart must not forget this patient's results
        body = {"sessionId": session.id, "text": res.text, "results": res.results, "status": res.status, "language": session.lang}
        if res.error:
            body["error"] = res.error
        return body

    if s.ui_dir and Path(s.ui_dir).is_dir():                   # serve the UI from the same address (the launcher does this)
        app.mount("/", StaticFiles(directory=s.ui_dir, html=True), name="ui")
    return app


app = create_app()
