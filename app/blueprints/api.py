"""JSON API. Same session login and CSRF rules as the pages (send X-CSRF-Token on POST)."""
from flask import Blueprint, current_app, jsonify, request

from app.security import csrf_token, current_user, login_required
from app.services import assessments as asm
from app.services import model_service as ms
from app.services import patients as pt

bp = Blueprint("api", __name__, url_prefix="/api")


@bp.get("/health")
def health():
    return jsonify(status="ok", stages={s["short"]: ms.stage_available(s["n"])[0] for s in ms.STAGES})


@bp.get("/csrf")
@login_required
def csrf():
    return jsonify(token=csrf_token())


@bp.get("/models")
@login_required
def models():
    out = []
    for s in ms.STAGES:
        ok, why = ms.stage_available(s["n"])
        entry = {"stage": s["n"], "name": s["name"], "available": ok, "reason": why or None}
        if ok:
            m = ms.get_model(s["key"])
            entry.update(features=[{k: f[k] for k in ("name", "label", "kind", "unit")} for f in m.meta["features"]],
                         min_fields=m.min_filled, holdout_auc=m.meta["test_metrics"]["auc"],
                         threshold=m.meta["threshold"])
        out.append(entry)
    return jsonify(models=out)


@bp.get("/patients")
@login_required
def patients():
    return jsonify(patients=[{k: r[k] for k in ("patient_id", "full_name", "age", "sex")}
                             for r in pt.search(request.args.get("q", "")[:60])])


@bp.post("/patients")
@login_required
def create_patient():
    data = request.get_json(silent=True) or {}
    clean, errors = pt.validate_registration({**data, "consent": "1" if data.get("consent") is True else ""})
    if errors:
        return jsonify(errors=errors), 422
    pid = pt.register(clean, current_user()["name"], current_app.config["CONSENT_VERSION"])
    return jsonify(patient_id=pid), 201


@bp.get("/patients/<pid>")
@login_required
def patient(pid):
    p = pt.get(pid) if pt.PID_RE.match(pid) else None
    if p is None:
        return jsonify(error="Patient not found."), 404
    tray = asm.tray(pid)
    return jsonify(patient={k: p[k] for k in ("patient_id", "full_name", "age", "sex", "created_at")},
                   stages=[{"stage": t["n"], "name": t["name"], "status": t["status"],
                            "score": t["latest"]["score"] if t["latest"] else None,
                            "band": t["latest"]["band"] if t["latest"] else None} for t in tray])


@bp.post("/patients/<pid>/stages/<int:n>")
@login_required
def predict(pid, n):
    if not (pt.PID_RE.match(pid) and pt.get(pid)):
        return jsonify(error="Patient not found."), 404
    ok, why = ms.stage_available(n)
    if not ok:
        return jsonify(error=why), 409
    model = ms.get_model(ms.stage_info(n)["key"])
    raw = request.get_json(silent=True) or {}
    values, errors, warnings = model.clean({k: raw.get(k) for k in model.selected})
    if errors:
        return jsonify(errors=errors), 422
    result = model.predict(values)
    aid = asm.save(pid, n, values, result, warnings, current_user()["name"])
    return jsonify(assessment_id=aid, score=result["score"], band=result["band"], filled=result["n_filled"],
                   total=result["n_total"], warnings=warnings), 201
