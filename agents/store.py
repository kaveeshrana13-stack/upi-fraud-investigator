"""Tiny JSON store for finished cases (the Streamlit queue reads from here)."""
import json
import os
from pathlib import Path

DEFAULT = Path(__file__).resolve().parent.parent / "logs" / "cases.json"


def _path() -> Path:
    return Path(os.environ.get("CASES_PATH", DEFAULT))


def load_all() -> dict:
    try:
        return json.loads(_path().read_text())
    except Exception:
        return {}


def load_case(txn_id: str):
    return load_all().get(txn_id)


def save_case(case: dict) -> None:
    allc = load_all()
    allc[case["txn_id"]] = case
    p = _path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(allc, default=str))
