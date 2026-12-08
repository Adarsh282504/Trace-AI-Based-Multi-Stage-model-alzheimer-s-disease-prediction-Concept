from flask import Blueprint, current_app, redirect, render_template, request, session, url_for

from app import security as sec
from app.db import get_db
from app.services.patients import now

bp = Blueprint("auth", __name__)


def _safe_next(path: str | None) -> str:
    return path if path and path.startswith("/") and not path.startswith("//") else url_for("dashboard.home")


@bp.route("/login", methods=["GET", "POST"])
def login():
    cfg_missing = not (current_app.config["STAFF_PASSWORD"] or current_app.config["ADMIN_PASSWORD"])
    error = None
    if request.method == "POST":
        ip = request.remote_addr or "?"
        wait = sec.locked_out(ip)
        if wait:
            error = f"Too many failed attempts. Try again in {wait} seconds."
        else:
            user = request.form.get("username", "")
            if sec.check_password(user, request.form.get("password", "")):
                sec.clear_failures(ip)
                session.clear()
                session["user"] = {"name": user, "role": "admin" if user == "admin" else "staff"}
                session.permanent = True
                db = get_db()
                db.execute("INSERT INTO audit_log (ts, actor, action, target) VALUES (?,?,?,?)",
                           (now(), user, "login", None))
                db.commit()
                return redirect(_safe_next(request.args.get("next")))
            sec.record_failure(ip)
            error = "That username and password do not match."
    return render_template("login.html", error=error, cfg_missing=cfg_missing)


@bp.post("/logout")
def logout():
    session.clear()
    return redirect(url_for("auth.login"))
