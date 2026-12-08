import csv
import io

from flask import Blueprint, Response, abort, flash, redirect, render_template, request, url_for

from app.blueprints.patients import load_patient_or_404
from app.db import get_db
from app.security import admin_required, current_user
from app.services import assessments as asm
from app.services import patients as pt

bp = Blueprint("admin", __name__, url_prefix="/admin")


@bp.get("/")
@admin_required
def index():
    q = request.args.get("q", "").strip()[:60]
    db = get_db()
    recent = db.execute(
        "SELECT a.*, p.full_name FROM assessments a JOIN patients p ON p.patient_id = a.patient_id "
        "WHERE (? = '' OR a.patient_id LIKE ? OR p.full_name LIKE ?) ORDER BY a.created_at DESC, a.id DESC LIMIT 100",
        (q, f"%{q}%", f"%{q}%")).fetchall()
    log = db.execute("SELECT * FROM audit_log ORDER BY id DESC LIMIT 25").fetchall()
    return render_template("admin.html", rows=asm.worklist(q), recent=recent, log=log, q=q)


@bp.post("/patients/<pid>/delete")
@admin_required
def delete_patient(pid):
    load_patient_or_404(pid)
    if request.form.get("confirm") != pid:
        flash("Type the patient ID exactly to confirm deletion.", "error")
        return redirect(url_for("admin.index"))
    pt.delete(pid, current_user()["name"])
    flash(f"Deleted {pid} and all of their results.", "ok")
    return redirect(url_for("admin.index"))


@bp.post("/assessments/<int:aid>/delete")
@admin_required
def delete_assessment(aid):
    if asm.get(aid) is None:
        abort(404)
    asm.delete(aid, current_user()["name"])
    flash("Result deleted. That stage is pending again unless an earlier run exists.", "ok")
    return redirect(url_for("admin.index"))


@bp.get("/export.csv")
@admin_required
def export():
    db = get_db()
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(["patient_id", "age", "sex", "stage", "score", "band", "fields_filled", "fields_total",
                "model_trained_at", "assessed_at"])
    for r in db.execute("SELECT p.patient_id, p.age, p.sex, a.stage, a.score, a.band, a.n_filled, a.n_total, "
                        "a.model_trained_at, a.created_at FROM assessments a JOIN patients p "
                        "ON p.patient_id = a.patient_id ORDER BY a.created_at"):
        w.writerow(list(r))
    return Response(out.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=trace_results.csv"})
