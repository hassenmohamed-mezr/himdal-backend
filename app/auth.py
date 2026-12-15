"""One shared login for the whole site (HTTP Basic), for showing a demo over a public link.

Off unless both are set (in .env):
    HIMDAL_AUTH_USER=himdal-admin
    HIMDAL_AUTH_HASH='$2b$14$...'     bcrypt hash of the password, never the password itself

Every request needs the login, the UI and the settings screen included. One exception: /api/health from this
computer itself (the launcher checks it), unless the request came through a tunnel or proxy (it then carries a
forwarding header). A correct login is remembered in memory as a SHA-256 of the header, so bcrypt (slow on purpose)
runs once per browser, not on every request.
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import threading

import bcrypt
from starlette.responses import PlainTextResponse

LOCAL = {"127.0.0.1", "::1", "localhost"}
FORWARD_HEADERS = ("cf-connecting-ip", "x-forwarded-for", "forwarded", "x-real-ip")


def _came_through_proxy(scope_headers) -> bool:
    names = {k.decode("latin-1").lower() for k, _ in scope_headers}
    return any(h in names for h in FORWARD_HEADERS)


class BasicAuth:
    """Pure ASGI middleware, so it also guards the static UI and streaming responses."""

    def __init__(self, app, user: str, password_hash: str):
        self.app = app
        self.user = user
        self.hash = password_hash.encode()
        self._ok: set[str] = set()
        self._lock = threading.Lock()

    def _check(self, header: str) -> bool:
        digest = hashlib.sha256(header.encode()).hexdigest()
        if digest in self._ok:
            return True
        if not header.lower().startswith("basic "):
            return False
        try:
            user, _, password = base64.b64decode(header[6:].strip(), validate=True).decode("utf-8").partition(":")
        except (binascii.Error, UnicodeDecodeError, ValueError):
            return False
        user_ok = hmac.compare_digest(user.encode(), self.user.encode())
        try:
            pw_ok = bcrypt.checkpw(password.encode(), self.hash)
        except ValueError:                                     # malformed hash in .env
            return False
        if user_ok and pw_ok:
            with self._lock:
                self._ok.add(digest)
            return True
        return False

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        headers = scope.get("headers") or []
        client = (scope.get("client") or ("", 0))[0]
        if scope.get("path") == "/api/health" and client in LOCAL and not _came_through_proxy(headers):
            return await self.app(scope, receive, send)
        auth = next((v.decode("latin-1") for k, v in headers if k == b"authorization"), "")
        if auth and self._check(auth):
            return await self.app(scope, receive, send)
        resp = PlainTextResponse("Sign in required.", status_code=401,
                                 headers={"WWW-Authenticate": 'Basic realm="HIMDAL", charset="UTF-8"', "Cache-Control": "no-store"})
        await resp(scope, receive, send)
