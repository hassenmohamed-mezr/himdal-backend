"""HIMDAL backend. Run:  uvicorn app.main:app --port 8000

POST /api/chat   multipart: sessionId, message, clinical (JSON, optional), image (file, optional), language (ar|en, optional)
              -> {"sessionId", "text", "results": [{"tool","status","data"}], "language", "error"?}
GET  /api/health
"""
from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError

from .agent import Agent, GroqClient
from .config import Settings, get_settings
from .sessions import SessionStore
from .tools import Attachments, PatientStrict, Toolbox

ALLOWED_IMAGE = {".dcm", ".dicom", ".png", ".jpg", ".jpeg"}


def create_app(settings: Settings | None = None, groq_http: httpx.Client | None = None, tools_http: httpx.Client | None = None) -> FastAPI:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("himdal").setLevel(logging.INFO)
    s = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if not s.groq_api_key:
            print("WARNING: GROQ_API_KEY is not set (put it in .env). Chat will answer with a configuration message.")
        yield

    app = FastAPI(title="HIMDAL backend", lifespan=lifespan)
    app.add_middleware(CORSMiddleware, allow_origins=list(s.cors_origins), allow_methods=["*"], allow_headers=["*"])
    toolbox = Toolbox(s, tools_http)
    agent = Agent(s, GroqClient(s, groq_http), toolbox)
    sessions = SessionStore()
    app.state.settings, app.state.agent, app.state.sessions = s, agent, sessions

    @app.get("/api/health")
    def health():
        return {"ok": True, "llm_key_configured": bool(s.groq_api_key), "llm_key_source": s.key_source, "llm_model": s.groq_model,
                "mock_tools": s.mock_tools, "tools_reachable": toolbox.reachable()}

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
            att.image = (image.filename, blob)
        session = sessions.get(sessionId)
        with session.lock:                                     # one turn at a time per conversation
            res = agent.run(session, message, att, language)
        body = {"sessionId": session.id, "text": res.text, "results": res.results, "language": session.lang}
        if res.error:
            body["error"] = res.error
        return body

    if s.ui_dir and Path(s.ui_dir).is_dir():                   # optional: serve the UI from the same address
        app.mount("/", StaticFiles(directory=s.ui_dir, html=True), name="ui")
    return app


app = create_app()
