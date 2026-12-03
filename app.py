"""Launcher: `python app.py [--port 8000] [--host 127.0.0.1] [--no-browser]`.

Starts the FastAPI server (API + HTML frontend) and opens the browser.
"""
from __future__ import annotations

import argparse
import threading
import webbrowser

import uvicorn


def main() -> None:
    ap = argparse.ArgumentParser(description="CreditRisk AI – Intelligent Loan Portfolio & Policy Optimization")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--reload", action="store_true", help="auto-reload on code changes (development)")
    a = ap.parse_args()
    url = f"http://{a.host}:{a.port}/"
    if not a.no_browser:
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    print(f"CreditRisk AI running at {url}  (API docs: {url}docs)")
    uvicorn.run("backend.main:app", host=a.host, port=a.port, reload=a.reload, log_level="info")


if __name__ == "__main__":
    main()
