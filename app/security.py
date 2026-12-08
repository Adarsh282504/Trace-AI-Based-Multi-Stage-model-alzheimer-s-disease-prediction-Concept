"""Sessions, CSRF, role checks, login throttling and response headers."""
from __future__ import annotations

import hmac
import secrets
import time
from functools import wraps

from flask import abort, current_app, g, jsonify, redirect, request, session, url_for

_failures: dict[str, list[float]] = {}


def csrf_token() -> str:
    if "csrf" not in session:
        session["csrf"] = secrets.token_urlsafe(32)
    return session["csrf"]


def check_csrf() -> None:
    sent = request.form.get("csrf_token") or request.headers.get("X-CSRF-Token", "")
    if not sent or not hmac.compare_digest(sent, session.get("csrf", "")):
        abort(400, "Your session token is missing or expired. Reload the page and try again.")


def current_user() -> dict | None:
    return session.get("user")


def _wants_json() -> bool:
    return request.path.startswith("/api/")


def login_required(view):
    @wraps(view)
    def wrapped(*a, **kw):
        if not current_user():
            if _wants_json():
                return jsonify(error="Sign in required."), 401
            return redirect(url_for("auth.login", next=request.path))
        return view(*a, **kw)
    return wrapped


def admin_required(view):
    @wraps(view)
    def wrapped(*a, **kw):
        user = current_user()
        if not user:
            if _wants_json():
                return jsonify(error="Sign in required."), 401
            return redirect(url_for("auth.login", next=request.path))
        if user["role"] != "admin":
            abort(403, "This page is for the admin account.")
        return view(*a, **kw)
    return wrapped


def locked_out(ip: str) -> int:
    """Seconds remaining on a login lock, or 0."""
    now = time.time()
    cfg = current_app.config
    recent = [t for t in _failures.get(ip, []) if now - t < cfg["LOGIN_LOCK_SECONDS"]]
    _failures[ip] = recent
    if len(recent) >= cfg["LOGIN_MAX_FAILURES"]:
        return int(cfg["LOGIN_LOCK_SECONDS"] - (now - recent[0])) + 1
    return 0


def record_failure(ip: str) -> None:
    _failures.setdefault(ip, []).append(time.time())


def clear_failures(ip: str) -> None:
    _failures.pop(ip, None)


def check_password(user: str, password: str) -> bool:
    expected = {"staff": current_app.config["STAFF_PASSWORD"],
                "admin": current_app.config["ADMIN_PASSWORD"]}.get(user, "")
    if not expected:  # credentials not configured -> nobody can sign in
        return False
    return hmac.compare_digest(password.encode(), expected.encode())


def install_hooks(app) -> None:
    @app.before_request
    def _csrf_guard():
        if request.method in ("POST", "PUT", "PATCH", "DELETE") and request.endpoint != "static":
            check_csrf()

    @app.context_processor
    def _inject():
        return {"csrf_token": csrf_token, "user": current_user()}

    @app.after_request
    def _headers(resp):
        resp.headers["Content-Security-Policy"] = (
            "default-src 'self'; img-src 'self' data:; style-src 'self'; script-src 'self'; "
            "frame-ancestors 'none'; form-action 'self'; base-uri 'self'")
        resp.headers["X-Content-Type-Options"] = "nosniff"
        resp.headers["X-Frame-Options"] = "DENY"
        resp.headers["Referrer-Policy"] = "no-referrer"
        if request.endpoint != "static":
            resp.headers["Cache-Control"] = "no-store"
        return resp
