"""Start the web app.  python run.py   (add --dev for the Flask debug server)"""
import os
import sys

from app import create_app

app = create_app()

if __name__ == "__main__":
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "5000"))
    if app.config["SECRET_KEY_IS_EPHEMERAL"]:
        print("Note: SECRET_KEY is not set, so sessions reset on restart. Run setup_windows.bat to create .env.")
    if "--dev" in sys.argv:
        app.run(host=host, port=port, debug=True)
    else:
        try:
            from waitress import serve
            print(f"Serving on http://{host}:{port}  (Ctrl+C to stop)")
            serve(app, host=host, port=port)
        except ImportError:
            app.run(host=host, port=port, debug=False)
