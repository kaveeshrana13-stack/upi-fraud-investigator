"""Shared helpers for the investigation tools.

Rules every tool follows:
  * read-only access to the synthetic SQLite DB
  * `as_of` is mandatory: nothing after the flagged transaction may be used
  * return FACTS only (no fraud/legit verdicts); empty result => found=False, "no data found"
"""
from __future__ import annotations

import datetime as dt
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "upi.db"
TS_FMT = "%Y-%m-%d %H:%M:%S"
NO_DATA = "no data found"


def connect() -> sqlite3.Connection:
    # read-only: tools can never modify transaction data
    return sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)


def to_dt(x) -> dt.datetime:
    if isinstance(x, pd.Timestamp):
        return x.to_pydatetime()
    if isinstance(x, dt.datetime):
        return x
    return dt.datetime.fromisoformat(str(x).replace("T", " "))


def s(x: dt.datetime) -> str:
    return x.strftime(TS_FMT)


def query(sql: str, params: tuple = ()) -> pd.DataFrame:
    con = connect()
    try:
        df = pd.read_sql(sql, con, params=params)
    finally:
        con.close()
    if "timestamp" in df.columns:
        df["ts"] = pd.to_datetime(df["timestamp"])
    return df


def _plain(o):
    """Make values JSON-safe (numpy / pandas / datetime -> python)."""
    if isinstance(o, dict):
        return {str(k): _plain(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [_plain(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else round(float(o), 2)
    if isinstance(o, float):
        return None if o != o else round(o, 2)
    if isinstance(o, (pd.Timestamp, dt.datetime)):
        return s(to_dt(o))
    return o


def result(tool: str, args: dict, found: bool, summary: str, facts: list[dict], data: dict | None = None) -> dict:
    """Standard tool output. `facts` are the ONLY things an agent may cite."""
    return _plain({"tool": tool, "args": args, "found": found, "summary": summary,
                   "facts": facts, "data": data or {}})


def no_data(tool: str, args: dict, what: str) -> dict:
    return result(tool, args, False, f"{NO_DATA}: {what}", [{"finding": what, "value": NO_DATA}])


def fact(finding: str, value) -> dict:
    return {"finding": finding, "value": value}


def human_age(delta: dt.timedelta) -> str:
    h = delta.total_seconds() / 3600
    if h < 48:
        return f"{h:.1f} hours"
    return f"{h / 24:.0f} days"
