"""Create .env with random secrets if it does not exist. Passwords are printed once."""
import secrets
from pathlib import Path

env = Path(__file__).resolve().parent.parent / ".env"
if env.exists():
    print(".env already exists - left unchanged.")
else:
    staff, admin = secrets.token_urlsafe(9), secrets.token_urlsafe(9)
    env.write_text(f"SECRET_KEY={secrets.token_hex(32)}\nSTAFF_PASSWORD={staff}\nADMIN_PASSWORD={admin}\n",
                   encoding="utf-8")
    print("Created .env with new credentials (also saved in that file):")
    print(f"   staff password: {staff}")
    print(f"   admin password: {admin}")
