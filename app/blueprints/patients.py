from flask import Blueprint, abort, current_app, flash, redirect, render_template, request, url_for

from app.security import current_user, login_required
from app.services import assessments as asm
from app.services import patients as pt

bp = Blueprint("patients", __name__)


def load_patient_or_404(pid: str):
    if not pt.PID_RE.match(pid):
        abort(404)
    p = pt.get(pid)
    if p is None:
        abort(404)
    return p


@bp.route("/patients/new", methods=["GET", "POST"])
@login_required
def register():
    errors, form = {}, {}
    if request.method == "POST":
        form = request.form
        clean, errors = pt.validate_registration(form)
        if not errors:
            pid = pt.register(clean, current_user()["name"], current_app.config["CONSENT_VERSION"])
            flash(f"Registered. The patient ID is {pid}.", "ok")
            return redirect(url_for("patients.detail", pid=pid))
    return render_template("patient_new.html", errors=errors, form=form, consent_text=pt.CONSENT_TEXT)


@bp.get("/patients/<pid>")
@login_required
def detail(pid):
    p = load_patient_or_404(pid)
    history = [asm.decode(r) for r in asm.for_patient(pid)]
    return render_template("patient_detail.html", p=p, tray=asm.tray(pid), history=history)
