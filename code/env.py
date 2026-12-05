"""Load KEY=value lines from the project's .env file, if there is one.
Variables already set (for example by a hosting service) are never overwritten."""
import os
from pathlib import Path


def load(path=Path(__file__).resolve().parent.parent / ".env"):
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        name, found, value = line.strip().partition("=")
        if found and value and not name.startswith("#"):
            os.environ.setdefault(name.strip(), value.strip().strip("\"'"))


load()
