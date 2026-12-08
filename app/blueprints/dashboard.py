import json

from flask import Blueprint, abort, render_template, request, send_from_directory

from app.security import login_required
from app.services import assessments as asm
from app.services import model_service as ms
from ml.common import REPORT_DIR

bp = Blueprint("dashboard", __name__)


@bp.get("/")
@login_required
def home():
    q = request.args.get("q", "").strip()[:60]
    try:
        pending = int(request.args.get("pending", "0"))
    except ValueError:
        pending = 0
    pending = pending if pending in (1, 2, 3) else None
    return render_template("home.html", rows=asm.worklist(q, pending), q=q, pending=pending,
                           summary=asm.summary(), stages=ms.STAGES)


@bp.get("/models")
@login_required
def models():
    items = []
    for s in ms.STAGES:
        ok, why = ms.stage_available(s["n"])
        items.append({**s, "ok": ok, "why": why, "meta": ms.get_model(s["key"]).meta if ok else None})
    return render_template("models.html", items=items)


_REPORT_IMAGES = {"correlation_with_label", "correlation_selected_features", "roc", "missing_fields"}


@bp.get("/reports/<key>/<name>.png")
@login_required
def report_image(key, name):
    if key not in ("stage1", "stage2", "stage3") or name not in _REPORT_IMAGES:
        abort(404)
    return send_from_directory(REPORT_DIR / key, f"{name}.png", max_age=3600)
