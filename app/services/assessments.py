"""Stage-wise result storage and the cross-stage overview (orchestration)."""
from __future__ import annotations

import json

from app.db import get_db
from app.services import model_service as ms
from app.services.patients import now


def save(pid: str, stage: int, values: dict, result: dict, warnings: list[str], actor: str) -> int:
    model = ms.get_model(ms.stage_info(stage)["key"])
    db = get_db()
    cur = db.execute(
        "INSERT INTO assessments (patient_id, stage, status, inputs_json, score, band, n_filled, n_total, "
        "factors_json, warnings_json, model_trained_at, model_auc_holdout, created_at, created_by) "
        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (pid, stage, "completed", json.dumps(values), result["score"], result["band"], result["n_filled"],
         result["n_total"], json.dumps({"factors": result["factors"], "blank_labels": result["blank_labels"]}),
         json.dumps(warnings), model.meta["trained_at"], model.meta["test_metrics"]["auc"], now(), actor))
    db.execute("INSERT INTO audit_log (ts, actor, action, target) VALUES (?,?,?,?)",
               (now(), actor, f"assessment.stage{stage}", pid))
    db.commit()
    return cur.lastrowid


def get(aid: int):
    return get_db().execute("SELECT * FROM assessments WHERE id = ?", (aid,)).fetchone()


def for_patient(pid: str):
    return get_db().execute(
        "SELECT * FROM assessments WHERE patient_id = ? ORDER BY created_at DESC, id DESC", (pid,)).fetchall()


def delete(aid: int, actor: str) -> None:
    db = get_db()
    row = get(aid)
    db.execute("DELETE FROM assessments WHERE id = ?", (aid,))
    db.execute("INSERT INTO audit_log (ts, actor, action, target) VALUES (?,?,?,?)",
               (now(), actor, "assessment.delete", f"{row['patient_id']}#{aid}" if row else str(aid)))
    db.commit()


def decode(row) -> dict:
    d = dict(row)
    d["inputs"] = json.loads(d.pop("inputs_json"))
    f = json.loads(d.pop("factors_json"))
    d["factors"], d["blank_labels"] = f["factors"], f["blank_labels"]
    d["warnings"] = json.loads(d.pop("warnings_json"))
    return d


def tray(pid: str) -> list[dict]:
    """One entry per stage: latest completed assessment, or pending / unavailable."""
    rows = for_patient(pid)
    latest: dict[int, object] = {}
    for r in rows:  # already newest first
        latest.setdefault(r["stage"], r)
    out = []
    for s in ms.STAGES:
        ok, why = ms.stage_available(s["n"])
        r = latest.get(s["n"])
        status = "completed" if r else ("pending" if ok else "unavailable")
        out.append({**s, "status": status, "reason": why, "latest": dict(r) if r else None,
                    "runs": sum(1 for x in rows if x["stage"] == s["n"])})
    return out


def worklist(q: str = "", pending_stage: int | None = None, limit: int = 200) -> list[dict]:
    """Every patient with their per-stage status, for the dashboard and admin pages."""
    from app.services import patients as pt
    db = get_db()
    pats = pt.search(q, limit=1000)
    latest: dict[tuple[str, int], object] = {}
    for r in db.execute("SELECT * FROM assessments ORDER BY created_at ASC, id ASC"):
        latest[(r["patient_id"], r["stage"])] = r
    avail = {s["n"]: ms.stage_available(s["n"])[0] for s in ms.STAGES}
    rows = []
    for p in pats:
        cells = []
        for s in ms.STAGES:
            r = latest.get((p["patient_id"], s["n"]))
            status = "completed" if r else ("pending" if avail[s["n"]] else "unavailable")
            cells.append({"n": s["n"], "short": s["short"], "status": status, "band": r["band"] if r else None,
                          "score": r["score"] if r else None, "id": r["id"] if r else None})
        if pending_stage and cells[pending_stage - 1]["status"] != "pending":
            continue
        rows.append({"patient": p, "cells": cells,
                     "done": sum(c["status"] == "completed" for c in cells)})
        if len(rows) >= limit:
            break
    return rows


def summary() -> dict:
    db = get_db()
    n_pat = db.execute("SELECT COUNT(*) FROM patients").fetchone()[0]
    avail = [s["n"] for s in ms.STAGES if ms.stage_available(s["n"])[0]]
    complete = 0
    waiting = {n: 0 for n in avail}
    for r in worklist(limit=100000):
        done_av = [c for c in r["cells"] if c["n"] in avail and c["status"] == "completed"]
        if len(done_av) == len(avail):
            complete += 1
        for c in r["cells"]:
            if c["n"] in avail and c["status"] == "pending":
                waiting[c["n"]] += 1
    return {"patients": n_pat, "all_done": complete, "waiting": waiting, "available_stages": avail}
