"""Reads settings from the .env file in this folder (KEY=value lines; see .env.example) into the environment.
A value already set in the shell wins, so `MODEL=... python3 tests/oss_emotion_test.py` still works."""
import os
import pathlib

_f = pathlib.Path(__file__).resolve().parents[1] / ".env"
if _f.exists():
    for _line in _f.read_text().splitlines():
        _line = _line.strip()
        if _line and not _line.startswith("#") and "=" in _line:
            _k, _v = _line.split("=", 1)
            os.environ.setdefault(_k.strip(), _v.strip().strip('"').strip("'"))
