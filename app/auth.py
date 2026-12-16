"""One login for the whole site, for showing a demo over a public link.

Off unless both are set (in .env):
    HIMDAL_AUTH_USER=himdal-admin
    HIMDAL_AUTH_HASH='$2b$14$...'     bcrypt hash of the password, never the password itself

Signing in on /login sets an HttpOnly session cookie (signed with HMAC, 12 hours). HTTP Basic also works (scripts).
Open without signing in: the home page "/", "/login", its files under /site/, team photos under /team-photos/,
GET /api/team, POST /api/login, GET /api/session, and
/api/health from this computer itself (the launcher), unless that request came through a tunnel or proxy.
Everything else (the app under /app/, every other /api/...) needs the login.
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import os
import secrets
import threading
import time
from urllib.parse import quote

import bcrypt
from starlette.responses import JSONResponse, RedirectResponse

LOCAL = {"127.0.0.1", "::1", "localhost"}
FORWARD_HEADERS = ("cf-connecting-ip", "x-forwarded-for", "forwarded", "x-real-ip")
COOKIE = "himdal_session"
SESSION_S = 12 * 3600
PUBLIC_EXACT = {"/", "/login", "/favicon.ico", "/api/login", "/api/session", "/api/logout"}
PUBLIC_PREFIX = ("/site/", "/team-photos/", "/site-music/")
PUBLIC_GET = {"/api/team", "/api/music"}         # read-only; changing the team or the music needs the login
MAX_FAILS, FAIL_WINDOW_S, LOCK_S = 5, 600, 300


def _headers(scope) -> dict[str, str]:
    return {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers") or []}


def through_proxy(headers: dict[str, str]) -> bool:
    return any(h in headers for h in FORWARD_HEADERS)


def client_key(scope) -> str:
    h = _headers(scope)
    if h.get("cf-connecting-ip"):
        return h["cf-connecting-ip"].strip()
    if h.get("x-forwarded-for"):
        return h["x-forwarded-for"].split(",")[0].strip()
    return (scope.get("client") or ("?", 0))[0]


def is_https(scope) -> bool:
    h = _headers(scope)
    return scope.get("scheme") == "https" or h.get("x-forwarded-proto", "").lower() == "https" or '"https"' in h.get("cf-visitor", "")


class Auth:
    def __init__(self, user: str, password_hash: str, secret: str = ""):
        self.user = user
        self.hash = password_hash.encode()
        self.secret = (secret or os.environ.get("HIMDAL_SESSION_SECRET", "") or secrets.token_hex(32)).encode()
        self._basic_ok: set[str] = set()
        self._fails: dict[str, list[float]] = {}
        self._locked: dict[str, float] = {}
        self._lock = threading.Lock()

    # -------------------------------------------------- credentials
    def verify(self, user: str, password: str) -> bool:
        user_ok = hmac.compare_digest(user.encode(), self.user.encode())
        try:
            pw_ok = bcrypt.checkpw(password.encode(), self.hash)     # always run, so a wrong name costs the same time
        except ValueError:
            return False
        return user_ok and pw_ok

    def locked(self, key: str) -> bool:
        with self._lock:
            until = self._locked.get(key, 0)
            return until > time.time()

    def record(self, key: str, success: bool) -> None:
        now = time.time()
        with self._lock:
            if success:
                self._fails.pop(key, None)
                return
            fails = [t for t in self._fails.get(key, []) if now - t < FAIL_WINDOW_S] + [now]
            self._fails[key] = fails
            if len(fails) >= MAX_FAILS:
                self._locked[key] = now + LOCK_S
                self._fails.pop(key, None)

    # -------------------------------------------------- session cookie
    def _sign(self, payload: str) -> str:
        return hmac.new(self.secret, payload.encode(), hashlib.sha256).hexdigest()

    def new_token(self) -> str:
        payload = f"{self.user}|{int(time.time()) + SESSION_S}"
        return base64.urlsafe_b64encode(f"{payload}|{self._sign(payload)}".encode()).decode()

    def token_ok(self, token: str) -> bool:
        try:
            user, exp, sig = base64.urlsafe_b64decode(token.encode()).decode().split("|")
        except (binascii.Error, UnicodeDecodeError, ValueError):
            return False
        return (hmac.compare_digest(sig, self._sign(f"{user}|{exp}")) and user == self.user
                and exp.isdigit() and int(exp) > time.time())

    def cookie_header(self, token: str, https: bool, clear: bool = False) -> str:
        parts = [f"{COOKIE}={'' if clear else token}", "Path=/", "HttpOnly", "SameSite=Lax",
                 "Max-Age=0" if clear else f"Max-Age={SESSION_S}"]
        if https:
            parts.append("Secure")
        return "; ".join(parts)

    def signed_in(self, scope) -> bool:
        h = _headers(scope)
        for part in h.get("cookie", "").split(";"):
            name, _, value = part.strip().partition("=")
            if name == COOKIE and self.token_ok(value):
                return True
        auth = h.get("authorization", "")
        if auth.lower().startswith("basic "):
            digest = hashlib.sha256(auth.encode()).hexdigest()
            if digest in self._basic_ok:
                return True
            try:
                user, _, pw = base64.b64decode(auth[6:].strip(), validate=True).decode("utf-8").partition(":")
            except (binascii.Error, UnicodeDecodeError, ValueError):
                return False
            key = client_key(scope)
            if self.locked(key):
                return False
            ok = self.verify(user, pw)
            self.record(key, ok)
            if ok:
                with self._lock:
                    self._basic_ok.add(digest)
            return ok
        return False


class SiteGate:
    """ASGI middleware: lets public pages through, asks for the login everywhere else."""

    def __init__(self, app, auth: Auth):
        self.app, self.auth = app, auth

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        path = scope.get("path", "")
        if path in PUBLIC_EXACT or path.startswith(PUBLIC_PREFIX):
            return await self.app(scope, receive, send)
        if path in PUBLIC_GET and scope.get("method") in ("GET", "HEAD"):
            return await self.app(scope, receive, send)
        client = (scope.get("client") or ("", 0))[0]
        if path == "/api/health" and client in LOCAL and not through_proxy(_headers(scope)):
            return await self.app(scope, receive, send)
        if self.auth.signed_in(scope):
            return await self.app(scope, receive, send)
        if path.startswith("/api/"):
            resp = JSONResponse({"detail": "Sign in required."}, status_code=401, headers={"Cache-Control": "no-store"})
        else:
            resp = RedirectResponse("/login?next=" + quote(path, safe="/"), status_code=303)
        await resp(scope, receive, send)
