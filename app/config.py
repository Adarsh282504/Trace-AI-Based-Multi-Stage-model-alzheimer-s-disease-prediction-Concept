"""Configuration. Secrets come from environment variables or a local .env file."""
from __future__ import annotations

import os
import secrets
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_env(path: Path | None = None) -> None:
    """Tiny .env reader (KEY=VALUE lines). Real environment variables win."""
    path = path or ROOT / ".env"
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def build_config(overrides: dict | None = None) -> dict:
    load_env()
    cfg = {
        "SECRET_KEY": os.environ.get("SECRET_KEY") or secrets.token_hex(32),
        "SECRET_KEY_IS_EPHEMERAL": not os.environ.get("SECRET_KEY"),
        "DATABASE": os.environ.get("DATABASE_PATH") or str(ROOT / "instance" / "trace.sqlite3"),
        "STAFF_PASSWORD": os.environ.get("STAFF_PASSWORD", ""),
        "ADMIN_PASSWORD": os.environ.get("ADMIN_PASSWORD", ""),
        "SESSION_COOKIE_HTTPONLY": True,
        "SESSION_COOKIE_SAMESITE": "Lax",
        "SESSION_COOKIE_SECURE": os.environ.get("COOKIE_SECURE", "0") == "1",
        "PERMANENT_SESSION_LIFETIME": 60 * 60 * 8,
        "MAX_CONTENT_LENGTH": 64 * 1024,
        "LOGIN_MAX_FAILURES": 5,
        "LOGIN_LOCK_SECONDS": 60,
        "CONSENT_VERSION": "2026-11-v1",
    }
    cfg.update(overrides or {})
    return cfg
