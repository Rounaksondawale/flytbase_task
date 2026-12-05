"""Entry point for Vercel, which looks for `app` in a file like this one at the project root.
Locally, start the dashboard with: python code/server.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "code"))

from server import app  # noqa: E402,F401
