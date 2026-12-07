"""Calendar context: festivals / sale days / seasons on or before the transaction date (synthetic calendar).

Run by code (not chosen by the LLM) and logged like any tool, so evidence like 'this is Diwali' has a source.
It only lists calendar events and dates; whether one explains a payment (e.g. jewellery during wedding season)
is for the agent to infer.
"""
import datetime as dt
import json
from pathlib import Path

from tools.common import fact, result, to_dt

CAL = json.loads((Path(__file__).resolve().parent.parent / "data" / "festival_calendar.json").read_text())


def get_calendar_context(as_of) -> dict:
    d = to_dt(as_of).date()
    on, recent = [], []
    for e in CAL:
        s, en = dt.date.fromisoformat(e["start"]), dt.date.fromisoformat(e["end"])
        if s <= d <= en:
            on.append(e)
        elif en < d <= en + dt.timedelta(days=7) and e["type"] != "season":
            recent.append(e)
    facts = [fact(f"{e['type']} on this date", f"{e['name']} ({e['start']} to {e['end']})" if e["start"] != e["end"]
                  else f"{e['name']} ({e['start']})") for e in on]
    facts += [fact(f"{e['type']} in the previous 7 days", f"{e['name']} ({e['end']})") for e in recent]
    if not facts:
        facts = [fact("calendar events on this date or in the previous 7 days", "none in calendar")]
    return result("get_calendar_context", dict(as_of=str(as_of)), True,
                  f"{d}: " + (", ".join(e["name"] for e in on) if on else "no festival or event"), facts)
