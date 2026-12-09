import os
from pathlib import Path
import uvicorn

BASE_DIR = Path(__file__).resolve().parent
CERT_FILE = BASE_DIR / "certs" / "cert.pem"
KEY_FILE = BASE_DIR / "certs" / "key.pem"

if __name__ == "__main__":
    host = os.getenv("VOICE_HOST", "0.0.0.0")
    port = int(os.getenv("VOICE_PORT") or os.getenv("PORT") or "8000")

    if CERT_FILE.exists() and KEY_FILE.exists():
        uvicorn.run(
            "app.main:app",
            host=host,
            port=port,
            ssl_certfile=str(CERT_FILE),
            ssl_keyfile=str(KEY_FILE),
        )
    else:
        uvicorn.run("app.main:app", host=host, port=port)
