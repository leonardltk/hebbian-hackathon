"""Independent, durable sessions for practice, webcam-only and physical runs."""

import json
import math
import sqlite3
from copy import deepcopy
from datetime import datetime, timezone
from uuid import uuid4

from .learning import DEFAULT_BOX, Target, miss, next_plan
from .physics import simulate


class Problem(ValueError):
    """Operator-readable validation failure."""


def check(ok, message):
    if not ok:
        raise Problem(message)


def now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def fresh(mode, cap, target=None):
    return {
        "mode": mode,
        "id": uuid4().hex,
        "round": 1,
        "version": 0,
        "target": target or (DEFAULT_BOX.copy() if mode == "sim" else None),
        "cap": cap,
        "drops": 2 if mode == "sim" else 1,
        "records": [],
        "pending": None,
        "coach": None,
        "calibration": None,
        "created": now(),
    }


def current(state):
    return [
        r
        for r in state["records"]
        if r["round"] == state["round"] and r["plan"]["kind"] == "throw"
    ]


def proposal(state):
    return next_plan(state, (state["coach"] or {}).get("policy", "balanced"))


def view(state):
    rows = current(state)
    return {
        **state,
        "plan": proposal(state),
        "complete": len(rows) >= 10,
        "hits": sum(r["hit"] for r in rows),
        "attempts": len(rows),
    }


def set_target(state, target):
    box = Target.model_validate(target).model_dump()
    if state["mode"] == "sim":
        check(
            315 <= box["x"] <= 450 and abs(box["y"]) <= 75,
            "Keep the box inside the practice lane.",
        )
    else:
        c = state["calibration"]
        check(
            c
            and box["x"] - box["depth"] / 2 >= 0
            and box["x"] + box["depth"] / 2 <= c["length"]
            and abs(box["y"]) + box["width"] / 2 <= c["width"] / 2,
            "Mark both corners inside the mat.",
        )
    if current(state):
        state["round"] += 1
    state.update(target=box, coach=None)


def begin(state):
    check(state["target"], "Mark the target first.")
    check(not state["pending"], "Resolve the previous attempt first.")
    check(len(current(state)) < 10, "Start the next ten or move the box.")
    state["pending"] = {
        "id": uuid4().hex,
        "round": state["round"],
        "time": now(),
        "target": state["target"],
        "plan": proposal(state),
        "coach": state["coach"],
        "status": "review",
    }
    return state["pending"]


def observe(state, point, source, outcome=None):
    item = state["pending"]
    check(item and item["status"] == "review", "No completed attempt to score.")
    check(
        source in ("simulation", "tracking", "manual", "visual"),
        "Unknown observation source.",
    )
    check(outcome in (None, "in", "out"), "Select in or out.")
    if point is None:
        check(
            source == "visual" and outcome,
            "Mark a landing or confirm the result visually.",
        )
        score = {"dx": None, "dy": None, "error": None, "hit": outcome == "in"}
    else:
        check(
            isinstance(point, list)
            and len(point) == 2
            and all(type(p) in (float, int) and math.isfinite(p) for p in point),
            "Pick a valid landing.",
        )
        if state["mode"] != "sim":
            c = state["calibration"]
            check(
                0 <= point[0] <= c["length"] and abs(point[1]) <= c["width"] / 2,
                "Landing is outside the calibrated mat.",
            )
        score = miss(point, item["target"])
        if outcome:
            score["hit"] = outcome == "in"
    item.update(score, point=point, source=source, status="scored", confirmed=outcome)
    state["records"].append(item)
    if item["plan"]["kind"] == "drop":
        state["drops"] = max(0, state["drops"] - 1)
    state.update(pending=None, coach=None)
    return item


def practice(state):
    item = begin(state)
    motion = simulate(item["plan"], len(state["records"]) + 1)
    observe(state, motion["landing"], "simulation")
    return motion


class Store:
    """One local database. Replaced sessions stay available for export."""

    def __init__(self, path):
        self.db = sqlite3.connect(path)
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS lanes (id TEXT PRIMARY KEY, mode TEXT, saved TEXT, body TEXT)"
        )
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS events (at TEXT, session TEXT, kind TEXT, data TEXT)"
        )

    def load(self, mode, cap=1.8):
        row = self.db.execute(
            "SELECT body FROM lanes WHERE mode=? ORDER BY rowid DESC LIMIT 1", (mode,)
        ).fetchone()
        if row:
            return json.loads(row[0])
        return fresh(mode, cap)

    def save(self, state, kind, event=None):
        state["version"] += 1
        with self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO lanes VALUES (?,?,?,?)",
                (state["id"], state["mode"], now(), json.dumps(state, allow_nan=False)),
            )
            self.db.execute(
                "INSERT INTO events VALUES (?,?,?,?)",
                (now(), state["id"], kind, json.dumps(event, allow_nan=False)),
            )
        return deepcopy(state)

    def export(self, mode):
        return {
            "sessions": [
                json.loads(r[0])
                for r in self.db.execute(
                    "SELECT body FROM lanes WHERE mode=? ORDER BY rowid", (mode,)
                )
            ],
            "events": [
                {"time": t, "session": s, "action": k, "data": json.loads(v)}
                for t, s, k, v in self.db.execute(
                    "SELECT at,session,kind,data FROM events JOIN lanes ON lanes.id=events.session WHERE lanes.mode=? ORDER BY events.rowid",
                    (mode,),
                )
            ],
        }

    def close(self):
        self.db.close()
