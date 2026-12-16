"""Heimdall backend. Run:  uvicorn app.main:app --port 8000

POST /api/chat   multipart: sessionId, message, clinical (JSON, optional), image (file, optional), language (ar|en, optional)
              -> {"sessionId", "text", "results": [{"tool","status","data"}], "status": {"level","en","ar"}, "language", "error"?}
DELETE /api/patients/{id}   forget one patient: her results, the conversation and the saved copy
POST/DELETE /api/demo       load / remove the demo day (nine made-up patients, recorded results)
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
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError

from . import demo
from .agent import Agent
from .music import MAX_BYTES as MAX_MUSIC, MusicError, MusicStore
from .auth import Auth, SiteGate, client_key, is_https
from .config import Settings, get_settings
from .keys import _KEY_RE as KEY_FORMAT, KeyError_, KeyPool
from .llm import GroqClient
from .schemas import PatientStrict
from .sessions import SessionStore
from .team import TeamError, TeamStore
from .tools import Attachments, Toolbox

ALLOWED_IMAGE = {".dcm", ".dicom", ".png", ".jpg", ".jpeg"}


# The browser keeps the interface files but asks each time whether they changed. Without this it may run old scripts
# with a new page after an update, and buttons stop working.
FRESH = {"Cache-Control": "no-cache"}


class FreshFiles(StaticFiles):
    def file_response(self, *a, **kw):
        r = super().file_response(*a, **kw)
        r.headers.update(FRESH)
        return r


def create_app(settings: Settings | None = None, groq_http: httpx.Client | None = None, tools_http: httpx.Client | None = None) -> FastAPI:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("himdal").setLevel(logging.INFO)
    s = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if not pool.any_keys():
            print("WARNING: no Groq key yet. Add keys from Settings in the UI. Forms and images still give a written report.")
        yield

    app = FastAPI(title="Heimdall backend", lifespan=lifespan)
    auth: Auth | None = None
    if s.auth_user or s.auth_hash:
        if not (s.auth_user and s.auth_hash.startswith("$2")):
            raise SystemExit("HIMDAL_AUTH_USER and HIMDAL_AUTH_HASH must both be set (the hash is bcrypt, starting with $2).")
        auth = Auth(s.auth_user, s.auth_hash)
        app.add_middleware(SiteGate, auth=auth)                    # outermost: runs before CORS and routes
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
            raise HTTPException(403, "Keys can only be changed on the computer that runs Heimdall.")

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

    # ------------------------------------------------------------------ patients and the demo day
    @app.delete("/api/patients/{sid}")
    def forget_patient(sid: str):
        return {"ok": True, "known": sessions.remove(sid) > 0}   # unknown is fine: nothing is left either way

    films = s.keys_path().parent / "demo"

    @app.post("/api/demo")
    def load_demo():
        return {"patients": demo.load(sessions, films)}

    @app.delete("/api/demo")
    def remove_demo():
        return {"ok": True, "removed": sessions.remove(*demo.IDS)}

    @app.get("/api/demo/films/{name}", include_in_schema=False)
    def demo_film(name: str):
        p = demo.film_path(films, name)
        if p is None:
            raise HTTPException(404, "Not found")
        return FileResponse(p, headers={"Cache-Control": "private, max-age=3600"})

    # ------------------------------------------------------------------ sign in (only when HIMDAL_AUTH_* is set)
    @app.get("/api/session")
    def session_state(request: Request):
        return {"auth": auth is not None, "signedIn": auth is None or auth.signed_in(request.scope)}

    @app.post("/api/login")
    def login(request: Request, payload: dict = Body(...)):
        if auth is None:
            return {"ok": True}
        key = client_key(request.scope)
        if auth.locked(key):
            raise HTTPException(429, "Too many attempts. Try again in a few minutes.")
        ok = auth.verify(str(payload.get("username", "")).strip(), str(payload.get("password", "")))
        auth.record(key, ok)
        if not ok:
            raise HTTPException(401, "That username and password do not match.")
        return JSONResponse({"ok": True}, headers={"Set-Cookie": auth.cookie_header(auth.new_token(), is_https(request.scope)),
                                                   "Cache-Control": "no-store"})

    @app.post("/api/logout")
    def logout(request: Request):
        headers = {"Set-Cookie": auth.cookie_header("", is_https(request.scope), clear=True)} if auth else {}
        return JSONResponse({"ok": True}, headers=headers)

    # ------------------------------------------------------------------ team (public list, edits need the login)
    ui = Path(s.ui_dir) if s.ui_dir else None
    team = TeamStore(s.keys_path().parent, (ui / "site" / "team") if ui else None)
    app.state.team = team

    def team_call(fn, *a):
        try:
            return fn(*a)
        except TeamError as e:
            raise HTTPException(400, str(e))
        except KeyError:
            raise HTTPException(404, "No such team member.")

    async def read_photo(photo: UploadFile | None) -> bytes | None:
        if photo is None or not photo.filename:
            return None
        data = await photo.read(3 * 2**20 + 1)
        return data or None

    @app.get("/api/team")
    def team_list():
        return team.public()

    @app.get("/team-photos/{name}", include_in_schema=False)
    def team_photo(name: str):
        p = team.photo_path(name)
        if p is None:
            raise HTTPException(404, "Not found")
        return FileResponse(p, headers={"Cache-Control": "no-cache"})

    @app.post("/api/team")
    async def team_add(name: str = Form(...), role: str = Form(""), photo: UploadFile | None = File(None)):
        return team_call(team.add, name, role, await read_photo(photo))

    @app.post("/api/team/order")
    def team_order(payload: dict = Body(...)):
        ids = payload.get("ids")
        if not isinstance(ids, list) or not all(isinstance(i, str) for i in ids):
            raise HTTPException(400, "ids must be a list of member ids.")
        return team_call(team.reorder, ids)

    @app.post("/api/team/slots")
    def team_slots(payload: dict = Body(...)):
        try:
            n = int(payload.get("slots"))
        except (TypeError, ValueError):
            raise HTTPException(400, "slots must be a number.")
        return team_call(team.set_slots, n)

    @app.put("/api/team/{mid}")
    async def team_update(mid: str, name: str = Form(...), role: str = Form(""), photo: UploadFile | None = File(None)):
        return team_call(team.update, mid, name, role, await read_photo(photo))

    @app.delete("/api/team/{mid}")
    def team_remove(mid: str):
        return team_call(team.remove, mid)

    # ------------------------------------------------------------------ welcome music (visitors get the chosen track only)
    music = MusicStore(s.keys_path().parent)
    app.state.music = music

    def music_call(fn, *a):
        try:
            return fn(*a)
        except MusicError as e:
            raise HTTPException(400, str(e)) from e
        except KeyError as e:
            raise HTTPException(404, "No such track.") from e

    @app.get("/api/music")
    def music_public():
        return JSONResponse(music.public(), headers={"Cache-Control": "no-cache"})

    @app.get("/site-music/{name}", include_in_schema=False)
    def music_file(name: str):
        found = music.path(name)
        if found is None:
            raise HTTPException(404, "Not found")
        return FileResponse(found[0], media_type=found[1], headers={"Cache-Control": "public, max-age=604800"})   # the name is unique to the file

    @app.get("/api/music/library")
    def music_library():
        return music.library()

    @app.post("/api/music/library")
    def music_add(file: UploadFile = File(...), title: str = Form(""), seconds: float = Form(0)):
        return music_call(music.add, title or Path(file.filename or "").stem, file.file.read(MAX_MUSIC + 1), seconds)

    @app.put("/api/music/library/{tid}")
    def music_rename(tid: str, payload: dict = Body(...)):
        return music_call(music.rename, tid, payload.get("title"))

    @app.delete("/api/music/library/{tid}")
    def music_remove(tid: str):
        return music_call(music.remove, tid)

    @app.post("/api/music/settings")
    def music_settings(payload: dict = Body(...)):
        return music_call(music.settings, payload)

    # ------------------------------------------------------------------ pages: home "/", sign in "/login", the app "/app/"
    if ui and ui.is_dir():                                     # serve the UI from the same address (the launcher does this)
        def page(name: str, fallback: str):
            f = ui / name
            return FileResponse(f, headers=FRESH) if f.is_file() else RedirectResponse(fallback, status_code=303)

        @app.get("/", include_in_schema=False)
        def home():
            return page("home.html", "/app/")

        @app.get("/login", include_in_schema=False)
        def login_page(request: Request):
            if auth is None or auth.signed_in(request.scope):
                return RedirectResponse("/app/", status_code=303)
            return page("login.html", "/app/")

        @app.get("/app", include_in_schema=False)
        def app_no_slash():
            return RedirectResponse("/app/", status_code=307)

        if (ui / "site").is_dir():
            app.mount("/site", FreshFiles(directory=ui / "site"), name="site")
        app.mount("/app", FreshFiles(directory=ui, html=True), name="ui")
    return app


app = create_app()
