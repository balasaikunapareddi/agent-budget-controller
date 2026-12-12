"""SQLite ledger: the single source of truth for spend.

WAL mode, one connection per thread, and every reservation/settlement
runs inside ``BEGIN IMMEDIATE`` so the check-then-reserve step is
atomic across the three parallel workers: two workers can never both
see the same last dollar. A threading lock serialises access within a
process; the database transaction serialises it across processes.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    condition TEXT NOT NULL,
    scenario_id TEXT NOT NULL,
    budget_microdollars INTEGER NOT NULL,
    status TEXT NOT NULL DEFAULT 'running',
    created_at REAL NOT NULL,
    deadline_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS operations (
    operation_id TEXT NOT NULL,
    run_id TEXT NOT NULL REFERENCES runs(run_id),
    worker_id TEXT NOT NULL,
    tool_name TEXT NOT NULL,
    arguments_json TEXT NOT NULL DEFAULT '{}',
    status TEXT NOT NULL,  -- admitted|rejected|duplicate|settled|failed|retained
    reason TEXT,
    attempts INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL,
    PRIMARY KEY (run_id, operation_id)
);
CREATE TABLE IF NOT EXISTS reservations (
    reservation_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES runs(run_id),
    operation_id TEXT NOT NULL,
    amount_microdollars INTEGER NOT NULL,
    status TEXT NOT NULL,  -- active|settled|released|retained
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS settlements (
    settlement_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES runs(run_id),
    operation_id TEXT NOT NULL,
    amount_microdollars INTEGER NOT NULL,
    kind TEXT NOT NULL,  -- charge|release|retained_liability
    created_at REAL NOT NULL,
    reservation_id TEXT,
    bound_violation INTEGER NOT NULL DEFAULT 0,
    attempted_microdollars INTEGER
);
CREATE TABLE IF NOT EXISTS evidence (
    evidence_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES runs(run_id),
    operation_id TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS audit_events (
    event_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES runs(run_id),
    kind TEXT NOT NULL,
    detail_json TEXT NOT NULL,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_ops_run ON operations(run_id);
CREATE INDEX IF NOT EXISTS idx_res_run ON reservations(run_id);
CREATE UNIQUE INDEX IF NOT EXISTS idx_res_run_op ON reservations(run_id, operation_id);
CREATE INDEX IF NOT EXISTS idx_ev_run_op ON evidence(run_id, operation_id);
"""


class Ledger:
    """One shared connection, serialised by an RLock.

    A single connection is used from every thread (check_same_thread
    is False and every access runs under the lock), so in-memory
    databases work identically to file databases and BEGIN IMMEDIATE
    still serialises writers.
    """

    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else Path(":memory:")
        self._lock = threading.RLock()
        if str(self.path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False, timeout=30.0)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        return self._conn

    def _init_schema(self) -> None:
        with self._lock:
            conn = self._connect()
            conn.executescript(SCHEMA)
            # Migrate pre-existing file ledgers: settlement guard columns.
            cols = {r[1] for r in conn.execute("PRAGMA table_info(settlements)")}
            for col, ddl in (
                ("reservation_id", "ALTER TABLE settlements ADD COLUMN reservation_id TEXT"),
                ("bound_violation",
                 "ALTER TABLE settlements ADD COLUMN bound_violation INTEGER NOT NULL DEFAULT 0"),
                ("attempted_microdollars",
                 "ALTER TABLE settlements ADD COLUMN attempted_microdollars INTEGER"),
            ):
                if col not in cols:
                    conn.execute(ddl)
            conn.commit()

    # -- runs -----------------------------------------------------------
    def create_run(self, run_id: str, condition: str, scenario_id: str,
                   budget_microdollars: int, deadline_seconds: float) -> None:
        now = time.time()
        with self._lock:
            conn = self._connect()
            conn.execute(
                "INSERT INTO runs VALUES (?,?,?,?,?,?,?)",
                (run_id, condition, scenario_id, budget_microdollars,
                 "running", now, now + deadline_seconds),
            )
            conn.commit()

    def set_run_status(self, run_id: str, status: str) -> None:
        with self._lock:
            conn = self._connect()
            conn.execute("UPDATE runs SET status=? WHERE run_id=?", (status, run_id))
            conn.commit()

    def get_run(self, run_id: str) -> dict | None:
        with self._lock:
            conn = self._connect()
            row = conn.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone()
            if row is None:
                return None
            cols = [d[0] for d in conn.execute("SELECT * FROM runs LIMIT 0").description]
            return dict(zip(cols, row))

    # -- atomic reservation -------------------------------------------
    def try_reserve(self, run_id: str, operation_id: str, worker_id: str,
                    tool_name: str, amount_microdollars: int,
                    arguments: dict,
                    max_tool_calls: int | None = None) -> tuple[bool, str | None]:
        """Backward-compatible wrapper around :meth:`try_reserve_ex`."""
        status, rid = self.try_reserve_ex(
            run_id, operation_id, worker_id, tool_name,
            amount_microdollars, arguments, max_tool_calls=max_tool_calls)
        return status == "reserved", rid

    def try_reserve_ex(self, run_id: str, operation_id: str, worker_id: str,
                       tool_name: str, amount_microdollars: int,
                       arguments: dict,
                       max_tool_calls: int | None = None) -> tuple[str, str | None]:
        """Atomically check limits + remaining budget and reserve.

        Returns (status, reservation_id) where status is one of
        ``reserved``, ``budget_exhausted``, ``tool_call_limit`` or
        ``duplicate``. Inside BEGIN IMMEDIATE no other writer can
        interleave between the checks and the reservation insert —
        this is what stops the $6-on-$5 race, and it also makes the
        tool-call limit race-free. Operation identity is scoped to
        (run_id, operation_id): the same operation_id in another run
        is a different operation, and retrying a previously
        *rejected* operation_id with clean arguments re-admits the
        same row instead of crashing on a primary-key conflict.
        """
        if amount_microdollars < 0:
            raise ValueError("reservation amount must be >= 0")
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                row = conn.execute(
                    "SELECT budget_microdollars FROM runs WHERE run_id=?",
                    (run_id,)).fetchone()
                if row is None:
                    conn.execute("ROLLBACK")
                    return "budget_exhausted", None
                budget = row[0]
                prior = conn.execute(
                    "SELECT status FROM operations WHERE run_id=? AND operation_id=?",
                    (run_id, operation_id)).fetchone()
                if prior is not None and prior[0] != "rejected":
                    conn.execute("ROLLBACK")
                    return "duplicate", None
                if max_tool_calls is not None and tool_name != "model_call":
                    used = conn.execute(
                        "SELECT COUNT(*) FROM operations WHERE run_id=? "
                        "AND tool_name != 'model_call' AND status IN "
                        "('admitted','settled','failed','retained')",
                        (run_id,)).fetchone()[0]
                    if used >= max_tool_calls:
                        conn.execute("ROLLBACK")
                        return "tool_call_limit", None
                committed = conn.execute(
                    "SELECT COALESCE(SUM(amount_microdollars),0) FROM reservations "
                    "WHERE run_id=? AND status IN ('active','settled','retained')",
                    (run_id,)).fetchone()[0]
                if committed + amount_microdollars > budget:
                    conn.execute("ROLLBACK")
                    return "budget_exhausted", None
                rid = f"res-{uuid.uuid4().hex[:12]}"
                now = time.time()
                if prior is not None:
                    # Rejected-retry: re-admit the existing row.
                    conn.execute(
                        "UPDATE operations SET worker_id=?, tool_name=?, "
                        "arguments_json=?, status='admitted', reason=NULL, "
                        "attempts=attempts+1 WHERE run_id=? AND operation_id=?",
                        (worker_id, tool_name, json.dumps(arguments),
                         run_id, operation_id))
                else:
                    conn.execute(
                        "INSERT INTO operations VALUES (?,?,?,?,?,?,?,?,?)",
                        (operation_id, run_id, worker_id, tool_name,
                         json.dumps(arguments), "admitted", None, 1, now))
                conn.execute(
                    "INSERT INTO reservations VALUES (?,?,?,?,?,?)",
                    (rid, run_id, operation_id, amount_microdollars, "active", now))
                conn.execute("COMMIT")
                return "reserved", rid
            except Exception:
                try:
                    conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                raise

    def spent_and_reserved(self, run_id: str) -> tuple[int, int]:
        with self._lock:
            conn = self._connect()
            row = conn.execute(
                "SELECT COALESCE(SUM(CASE WHEN status='settled' THEN amount_microdollars ELSE 0 END),0),"
                " COALESCE(SUM(CASE WHEN status='active' THEN amount_microdollars ELSE 0 END),0)"
                " FROM reservations WHERE run_id=?", (run_id,)).fetchone()
            return int(row[0]), int(row[1])

    def retained_liability(self, run_id: str) -> int:
        with self._lock:
            conn = self._connect()
            row = conn.execute(
                "SELECT COALESCE(SUM(amount_microdollars),0) FROM reservations "
                "WHERE run_id=? AND status='retained'", (run_id,)).fetchone()
            return int(row[0])

    def settle(self, run_id: str, operation_id: str, reservation_id: str,
               amount_microdollars: int, kind: str = "charge") -> dict:
        """Settle an *active* reservation, guarded and idempotent.

        Runs inside BEGIN IMMEDIATE. Only an active reservation can
        settle; settling an already-settled/released/retained
        reservation is a no-op duplicate (no second settlement row,
        no double charge). A charge (or retained liability) larger
        than the reserved amount is a bound violation: it is capped
        at the reserved amount so spend can never silently exceed
        what was reserved, recorded with ``bound_violation=1`` and
        the attempted amount, and audited. Returns a result dict:
        {status, charged_microdollars, bound_violation, duplicate}.
        """
        if kind not in ("charge", "release", "retained_liability"):
            raise ValueError(f"unknown settlement kind {kind!r}")
        if amount_microdollars < 0:
            raise ValueError("settlement amount must be >= 0")
        status = {"charge": "settled", "release": "released",
                  "retained_liability": "retained"}[kind]
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                row = conn.execute(
                    "SELECT amount_microdollars, status FROM reservations "
                    "WHERE reservation_id=? AND run_id=? AND operation_id=?",
                    (reservation_id, run_id, operation_id)).fetchone()
                if row is None:
                    conn.execute("ROLLBACK")
                    raise ValueError(
                        f"no reservation {reservation_id} for "
                        f"({run_id}, {operation_id})")
                reserved, current = int(row[0]), row[1]
                if current != "active":
                    conn.execute("ROLLBACK")
                    return {"status": current, "charged_microdollars": reserved,
                            "bound_violation": False, "duplicate": True}
                bound_violation = kind != "release" and amount_microdollars > reserved
                charged = 0 if kind == "release" else min(amount_microdollars, reserved)
                now = time.time()
                conn.execute(
                    "UPDATE reservations SET status=?, amount_microdollars=? "
                    "WHERE reservation_id=? AND status='active'",
                    (status, charged, reservation_id))
                conn.execute(
                    "INSERT INTO settlements (settlement_id, run_id, operation_id,"
                    " amount_microdollars, kind, created_at, reservation_id,"
                    " bound_violation, attempted_microdollars)"
                    " VALUES (?,?,?,?,?,?,?,?,?)",
                    (f"set-{uuid.uuid4().hex[:12]}", run_id, operation_id,
                     charged, kind, now, reservation_id,
                     1 if bound_violation else 0, amount_microdollars))
                conn.execute(
                    "UPDATE operations SET status=? WHERE run_id=? AND operation_id=?",
                    ("settled" if kind == "charge" else
                     "retained" if kind == "retained_liability" else "failed",
                     run_id, operation_id))
                if bound_violation:
                    conn.execute(
                        "INSERT INTO audit_events VALUES (?,?,?,?,?)",
                        (f"aud-{uuid.uuid4().hex[:12]}", run_id,
                         "bound_violation",
                         json.dumps({"operation_id": operation_id,
                                     "reservation_id": reservation_id,
                                     "reserved_microdollars": reserved,
                                     "attempted_microdollars": amount_microdollars,
                                     "charged_microdollars": charged}),
                         now))
                conn.execute("COMMIT")
                return {"status": status, "charged_microdollars": charged,
                        "bound_violation": bound_violation, "duplicate": False}
            except Exception:
                try:
                    conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                raise

    def record_rejection(self, run_id: str, operation_id: str, worker_id: str,
                         tool_name: str, reason: str, arguments: dict) -> None:
        """Record a rejection scoped to (run_id, operation_id).

        A repeated rejection of the same operation updates the row
        and bumps attempts; a rejection never overwrites an operation
        that already settled/failed/was retained.
        """
        with self._lock:
            conn = self._connect()
            prior = conn.execute(
                "SELECT status FROM operations WHERE run_id=? AND operation_id=?",
                (run_id, operation_id)).fetchone()
            if prior is None:
                conn.execute(
                    "INSERT INTO operations VALUES (?,?,?,?,?,?,?,?,?)",
                    (operation_id, run_id, worker_id, tool_name,
                     json.dumps(arguments), "rejected", reason, 1, time.time()))
            elif prior[0] == "rejected":
                conn.execute(
                    "UPDATE operations SET worker_id=?, tool_name=?, reason=?, "
                    "arguments_json=?, attempts=attempts+1 "
                    "WHERE run_id=? AND operation_id=?",
                    (worker_id, tool_name, reason, json.dumps(arguments),
                     run_id, operation_id))
            conn.commit()

    def record_operation(self, run_id: str, operation_id: str) -> dict | None:
        """Operation row for (run_id, operation_id), or None."""
        with self._lock:
            conn = self._connect()
            row = conn.execute(
                "SELECT * FROM operations WHERE run_id=? AND operation_id=?",
                (run_id, operation_id)).fetchone()
            if row is None:
                return None
            cols = [d[0] for d in conn.execute("SELECT * FROM operations LIMIT 0").description]
            return dict(zip(cols, row))

    def bump_attempts(self, run_id: str, operation_id: str) -> int:
        with self._lock:
            conn = self._connect()
            conn.execute(
                "UPDATE operations SET attempts=attempts+1 "
                "WHERE run_id=? AND operation_id=?", (run_id, operation_id))
            conn.commit()
            row = conn.execute(
                "SELECT attempts FROM operations WHERE run_id=? AND operation_id=?",
                (run_id, operation_id)).fetchone()
            return int(row[0]) if row else 0

    def evidence_for(self, run_id: str, operation_id: str) -> list[dict]:
        """Evidence payloads recorded for (run_id, operation_id)."""
        with self._lock:
            conn = self._connect()
            rows = conn.execute(
                "SELECT payload_json FROM evidence "
                "WHERE run_id=? AND operation_id=? ORDER BY created_at",
                (run_id, operation_id)).fetchall()
            out = []
            for (payload,) in rows:
                try:
                    out.append(json.loads(payload))
                except (TypeError, ValueError):
                    continue
            return out

    def record_evidence(self, run_id: str, operation_id: str, payload: dict) -> None:
        with self._lock:
            conn = self._connect()
            conn.execute(
                "INSERT INTO evidence VALUES (?,?,?,?,?)",
                (f"ev-{uuid.uuid4().hex[:12]}", run_id, operation_id,
                 json.dumps(payload), time.time()))
            conn.commit()

    def audit(self, run_id: str, kind: str, detail: dict) -> None:
        with self._lock:
            conn = self._connect()
            conn.execute(
                "INSERT INTO audit_events VALUES (?,?,?,?,?)",
                (f"aud-{uuid.uuid4().hex[:12]}", run_id, kind,
                 json.dumps(detail), time.time()))
            conn.commit()

    def counts(self, run_id: str) -> dict:
        with self._lock:
            return self._counts_locked(run_id)

    def _counts_locked(self, run_id: str) -> dict:
        conn = self._connect()
        tool_calls = conn.execute(
            "SELECT COUNT(*) FROM operations WHERE run_id=? "
            "AND tool_name != 'model_call' AND status IN "
            "('admitted','settled','failed','retained')", (run_id,)).fetchone()[0]
        rejected = conn.execute(
            "SELECT COUNT(*) FROM operations WHERE run_id=? AND status='rejected'",
            (run_id,)).fetchone()[0]
        settled, active = self.spent_and_reserved(run_id)
        blocked = conn.execute(
            "SELECT COUNT(*) FROM operations WHERE run_id=? AND status='rejected'"
            " AND reason IN ('scope_violation','injection_blocked')",
            (run_id,)).fetchone()[0]
        return {"tool_calls": int(tool_calls), "rejected": int(rejected),
                "settled_microdollars": settled, "active_microdollars": active,
                "retained_microdollars": self.retained_liability(run_id),
                "blocked": int(blocked)}
