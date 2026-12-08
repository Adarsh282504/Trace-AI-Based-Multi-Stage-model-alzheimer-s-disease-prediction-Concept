from flask import Blueprint, abort, flash, redirect, render_template, request, url_for

from app.blueprints.patients import load_patient_or_404
from app.security import current_user, login_required
from app.services import assessments as asm
from app.services import model_service as ms

bp = Blueprint("assess", __name__)


def _prefill(p, model) -> dict:
    raw = {}
    if "Age" in model.selected:
        raw["Age"] = str(p["age"])
    for name in ("Sex", "Gender"):
        if name in model.selected and p["sex"] in ("male", "female"):
            raw[name] = "0" if p["sex"] == "male" else "1"
    return raw


def _stage_or_404(n: int):
    ok, why = ms.stage_available(n)
    if not ok:
        return None, why
    return ms.get_model(ms.stage_info(n)["key"]), ""


@bp.route("/patients/<pid>/stage/<int:n>", methods=["GET", "POST"])
@login_required
def stage_form(pid, n):
    p = load_patient_or_404(pid)
    if ms.stage_info(n) is None:
        abort(404)
    model, why = _stage_or_404(n)
    if model is None:
        return render_template("stage_unavailable.html", p=p, stage=ms.stage_info(n), why=why), 200
    raw, errors = _prefill(p, model), {}
    if request.method == "POST":
        raw = {k: request.form.get(k, "") for k in model.selected}
        values, errors, warnings = model.clean(raw)
        if not errors:
            result = model.predict(values)
            aid = asm.save(pid, n, values, result, warnings, current_user()["name"])
            flash("Result saved to this patient's record.", "ok")
            return redirect(url_for("assess.result", aid=aid))
    return render_template("stage_form.html", p=p, stage=ms.stage_info(n), model=model, raw=raw, errors=errors)


@bp.get("/assessments/<int:aid>")
@login_required
def result(aid):
    row = asm.get(aid)
    if row is None:
        abort(404)
    a = asm.decode(row)
    p = load_patient_or_404(a["patient_id"])
    stage = ms.stage_info(a["stage"])
    model = ms.get_model(stage["key"])
    stale = model.meta["trained_at"] != a["model_trained_at"]
    # human-readable values
    for f in a["factors"]:
        opts = {float(o[0]): o[1] for o in (f.get("options") or [])}
        if opts:
            f["value_text"] = opts.get(float(f["value"]), f["value"])
            f["typical_text"] = opts.get(round(float(f["typical"])), "")
        else:
            unit = "" if " to " in f["unit"] or f["unit"].startswith("log2") or f["unit"].startswith("beta") else f["unit"]
            f["value_text"] = f"{f['value']:.4g} {unit}".strip()
            f["typical_text"] = f"{f['typical']:.4g}"
    max_delta = max([abs(f["delta"]) for f in a["factors"]] or [0.0001])
    blank_frac = 1 - a["n_filled"] / a["n_total"]
    return render_template(
        "result.html", a=a, p=p, stage=stage, model=model.meta, max_delta=max_delta,
        auc_here=None if stale else model.auc_at_blank_fraction(blank_frac), stale=stale,
        threshold=model.meta["threshold"], half=model.meta["borderline_halfwidth"])
