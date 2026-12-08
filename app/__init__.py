"""Trace: staged Alzheimer's research screening prototype (Flask application factory)."""
from __future__ import annotations

from flask import Flask, jsonify, render_template, request

from app import db as dbm
from app import security
from app.config import ROOT, build_config


def create_app(overrides: dict | None = None) -> Flask:
    app = Flask(__name__, instance_path=str(ROOT / "instance"))
    app.config.update(build_config(overrides))
    dbm.init_db(app)
    app.teardown_appcontext(dbm.close_db)
    security.install_hooks(app)
    security._failures.clear()  # fresh login-throttle state for each app instance

    from app.blueprints import admin, api, assess, auth, dashboard, patients
    for m in (auth, dashboard, patients, assess, admin, api):
        app.register_blueprint(m.bp)

    @app.template_filter("pct")
    def pct(v):
        return f"{float(v) * 100:.0f}%"

    @app.template_filter("when")
    def when(s):
        return str(s)[:16].replace("T", " ") + " UTC"

    def _err(code, title, text):
        if request.path.startswith("/api/"):
            return jsonify(error=text), code
        return render_template("error.html", code=code, title=title, text=text), code

    @app.errorhandler(400)
    def _400(e):
        return _err(400, "That request could not be used", getattr(e, "description", "Bad request."))

    @app.errorhandler(403)
    def _403(e):
        return _err(403, "Not allowed", getattr(e, "description", "You do not have access to this page."))

    @app.errorhandler(404)
    def _404(e):
        return _err(404, "Nothing here", "That page or record does not exist.")

    @app.errorhandler(413)
    def _413(e):
        return _err(413, "Request too large", "The submitted form is larger than allowed.")

    @app.errorhandler(500)
    def _500(e):
        return _err(500, "Something went wrong", "The server hit an unexpected error. Nothing was saved.")

    return app
