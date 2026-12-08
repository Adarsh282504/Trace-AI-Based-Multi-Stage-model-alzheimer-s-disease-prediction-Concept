"""Patient registration and lookup."""
from __future__ import annotations

import re
import secrets
from datetime import datetime, timezone

from app.db import get_db

ALPHABET = "ABCDEFGHJKMNPQRSTUVWXYZ23456789"  # no 0/O/1/I/L to avoid misreading
PID_RE = re.compile(r"^AD-[A-HJKMNP-Z2-9]{6}$")
CONSENT_TEXT = (
    "I understand this is a student research prototype trained on simulated data. It does not diagnose "
    "Alzheimer's disease and must not be used to make medical decisions. The patient (or their "
    "representative) has agreed to these details being stored for this demonstration, and can ask for "
    "them to be deleted at any time."
)


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def new_patient_id() -> str:
    db = get_db()
    for _ in range(20):
        pid = "AD-" + "".join(secrets.choice(ALPHABET) for _ in range(6))
        if not db.execute("SELECT 1 FROM patients WHERE patient_id = ?", (pid,)).fetchone():
            return pid
    raise RuntimeError("Could not allocate a unique patient ID")


def validate_registration(form: dict) -> tuple[dict, dict]:
    errors, clean = {}, {}
    name = " ".join(str(form.get("full_name", "")).split())
    if not 2 <= len(name) <= 80:
        errors["full_name"] = "Enter the patient's name or initials (2 to 80 characters)."
    clean["full_name"] = name
    try:
        age = int(str(form.get("age", "")).strip())
        if not 18 <= age <= 120:
            raise ValueError
        clean["age"] = age
    except ValueError:
        errors["age"] = "Enter an age between 18 and 120."
    sex = str(form.get("sex", "")).strip()
    if sex not in ("male", "female", "undisclosed"):
        errors["sex"] = "Choose male, female or prefer not to say."
    clean["sex"] = sex
    if str(form.get("consent", "")) not in ("1", "on", "true", "True"):
        errors["consent"] = "Consent must be confirmed before a patient is registered."
    return clean, errors


def register(clean: dict, actor: str, consent_version: str) -> str:
    db = get_db()
    pid = new_patient_id()
    ts = now()
    db.execute(
        "INSERT INTO patients (patient_id, full_name, age, sex, consent_given, consent_text_version, "
        "consent_at, created_at, created_by) VALUES (?,?,?,?,?,?,?,?,?)",
        (pid, clean["full_name"], clean["age"], clean["sex"], 1, consent_version, ts, ts, actor))
    db.execute("INSERT INTO audit_log (ts, actor, action, target) VALUES (?,?,?,?)",
               (ts, actor, "patient.register", pid))
    db.commit()
    return pid


def get(pid: str):
    return get_db().execute("SELECT * FROM patients WHERE patient_id = ?", (pid,)).fetchone()


def search(q: str = "", limit: int = 200):
    q = q.strip()
    sql, args = "SELECT * FROM patients", []
    if q:
        sql += " WHERE patient_id LIKE ? OR full_name LIKE ?"
        like = f"%{q}%"
        args += [like, like]
    sql += " ORDER BY created_at DESC, id DESC LIMIT ?"
    args.append(limit)
    return get_db().execute(sql, args).fetchall()


def delete(pid: str, actor: str) -> None:
    db = get_db()
    db.execute("DELETE FROM patients WHERE patient_id = ?", (pid,))
    db.execute("INSERT INTO audit_log (ts, actor, action, target) VALUES (?,?,?,?)",
               (now(), actor, "patient.delete", pid))
    db.commit()
