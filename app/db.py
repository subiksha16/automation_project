"""Persistence for review queue and audit trail.

Supports two backends:
  * SQLite — when DATABASE_URL is unset (local dev). DB at SQLITE_DIR or ./data/.
  * Postgres — when DATABASE_URL is set (production). e.g. Neon, Supabase, RDS.

The wrapper translates SQLite-style API (?, lastrowid, executescript) to Postgres
on the fly, so the rest of the app uses one API.
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from . import config

logger = logging.getLogger("hr_db")

DATABASE_URL = (os.getenv("DATABASE_URL") or "").strip()
USE_POSTGRES = bool(DATABASE_URL)

_sqlite_dir_env = os.getenv("SQLITE_DIR")
if _sqlite_dir_env:
    DB_PATH = Path(_sqlite_dir_env) / "hr_console.db"
else:
    DB_PATH = Path(__file__).resolve().parent.parent / "data" / "hr_console.db"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


# ---------------------- Postgres adapter ----------------------

if USE_POSTGRES:
    import psycopg2
    import psycopg2.extras

    class _PgCursor:
        """Wraps a Postgres cursor to look like sqlite3.Cursor:
        - converts `?` placeholders to `%s`
        - exposes .lastrowid by appending RETURNING id to INSERTs
        - rows are RealDictRow (subscriptable by column name)
        """

        def __init__(self, cur):
            self._cur = cur
            self.lastrowid = None

        def execute(self, sql, params=()):
            sql_pg = self._translate(sql)
            is_insert = sql_pg.lstrip().upper().startswith("INSERT INTO")
            if is_insert and "RETURNING" not in sql_pg.upper():
                sql_pg = sql_pg.rstrip(";").rstrip() + " RETURNING id"
            try:
                self._cur.execute(sql_pg, params or ())
            except Exception:
                raise
            if is_insert:
                try:
                    row = self._cur.fetchone()
                    if row is not None:
                        self.lastrowid = row.get("id") if hasattr(row, "get") else row[0]
                except psycopg2.ProgrammingError:
                    self.lastrowid = None
            return self

        def executemany(self, sql, seq):
            sql_pg = self._translate(sql)
            self._cur.executemany(sql_pg, list(seq))
            return self

        def fetchone(self):
            return self._cur.fetchone()

        def fetchall(self):
            return self._cur.fetchall()

        @staticmethod
        def _translate(sql: str) -> str:
            # SQLite uses `?`, Postgres uses `%s`. Naïve but works for our queries
            # (no `?` ever appears in literals here).
            return sql.replace("?", "%s")

    class _PgConn:
        """Wraps a psycopg2 connection to look like sqlite3.Connection."""

        def __init__(self, dsn: str):
            self._conn = psycopg2.connect(dsn)
            self._conn.autocommit = False

        @property
        def row_factory(self):
            return None

        @row_factory.setter
        def row_factory(self, _):
            pass  # SQLite-only API; ignored

        def execute(self, sql, params=()):
            cur = self._conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
            return _PgCursor(cur).execute(sql, params)

        def executemany(self, sql, seq):
            cur = self._conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
            return _PgCursor(cur).executemany(sql, seq)

        def executescript(self, sql_script: str):
            # Postgres has no executescript; run statements separated by `;`.
            cur = self._conn.cursor()
            for stmt in (s.strip() for s in sql_script.split(";")):
                if stmt:
                    cur.execute(stmt)

        def commit(self):
            self._conn.commit()

        def rollback(self):
            self._conn.rollback()

        def close(self):
            self._conn.close()


# ---------------------- Connection factory ----------------------

@contextmanager
def get_conn():
    if USE_POSTGRES:
        conn = _PgConn(DATABASE_URL)
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()
    else:
        DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()


# ---------------------- Schema ----------------------

_CASES_SCHEMA_PG = """
CREATE TABLE IF NOT EXISTS cases (
    id SERIAL PRIMARY KEY,
    external_id TEXT UNIQUE,
    mailbox TEXT,
    subject TEXT NOT NULL,
    from_email TEXT NOT NULL,
    thread_id TEXT,
    status TEXT NOT NULL DEFAULT 'pending_review',
    confidence DOUBLE PRECISION,
    quality_score DOUBLE PRECISION,
    intent TEXT,
    recommended_action TEXT,
    retrieval_backend TEXT,
    top_snippet_score DOUBLE PRECISION,
    citation_count INTEGER,
    risk_level TEXT,
    draft_body TEXT,
    inbound_body TEXT,
    retrieved_snippets TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS audit_log (
    id SERIAL PRIMARY KEY,
    case_id INTEGER NOT NULL,
    action TEXT NOT NULL,
    actor TEXT NOT NULL,
    details TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS templates (
    id SERIAL PRIMARY KEY,
    category TEXT NOT NULL,
    title TEXT NOT NULL,
    body TEXT NOT NULL,
    trigger_phrases TEXT,
    auto_reply INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_cases_status ON cases(status);
CREATE INDEX IF NOT EXISTS idx_cases_thread ON cases(thread_id);
CREATE INDEX IF NOT EXISTS idx_audit_case ON audit_log(case_id);
CREATE INDEX IF NOT EXISTS idx_templates_category ON templates(category);
"""

_CASES_SCHEMA_SQLITE = """
CREATE TABLE IF NOT EXISTS cases (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    external_id TEXT UNIQUE,
    mailbox TEXT,
    subject TEXT NOT NULL,
    from_email TEXT NOT NULL,
    thread_id TEXT,
    status TEXT NOT NULL DEFAULT 'pending_review',
    confidence REAL,
    quality_score REAL,
    intent TEXT,
    recommended_action TEXT,
    retrieval_backend TEXT,
    top_snippet_score REAL,
    citation_count INTEGER,
    risk_level TEXT,
    draft_body TEXT,
    inbound_body TEXT,
    retrieved_snippets TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    case_id INTEGER NOT NULL,
    action TEXT NOT NULL,
    actor TEXT NOT NULL,
    details TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY (case_id) REFERENCES cases(id)
);
CREATE TABLE IF NOT EXISTS templates (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    category TEXT NOT NULL,
    title TEXT NOT NULL,
    body TEXT NOT NULL,
    trigger_phrases TEXT,
    auto_reply INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_cases_status ON cases(status);
CREATE INDEX IF NOT EXISTS idx_cases_thread ON cases(thread_id);
CREATE INDEX IF NOT EXISTS idx_audit_case ON audit_log(case_id);
CREATE INDEX IF NOT EXISTS idx_templates_category ON templates(category);
"""


# Starter auto-reply templates. Each carries its own `triggers` (one phrase per line) used
# for specific-phrase matching. Seeded once per title; HR edits/toggles them on the
# Templates page afterward. Replace these with your own organisation's standard answers.
# Tuple = (category, title, body, auto_reply, triggers).
_SIGN_OFF = f"Best regards,\n{config.HR_TEAM_NAME}"
_SEED_TEMPLATES: list[tuple[str, str, str, int, str]] = [
    (
        "Payroll",
        "Payslip — where to find it",
        "Hi,\n\n"
        "Thank you for reaching out. Your payslips are available in the payroll section of the "
        f"{config.PORTAL_NAME}. They are published after each pay run. If a payslip is missing "
        "for a completed pay period, please reply with the month and we will look into it.\n\n"
        + _SIGN_OFF,
        1,
        "payslip\npay slip\nsalary slip\ndownload my payslip\nwhere can i find my payslip\n"
        "payslip not available\npayslip for the month",
    ),
    (
        "Employment Verification",
        "Employment verification letter — how to request",
        "Hi,\n\n"
        "Thank you for your request. Employment verification letters are issued by HR on request. "
        f"Please submit the request through the {config.PORTAL_NAME} (or reply with your full name, "
        "employee ID, and the addressee the letter should be made out to). Letters are typically "
        "issued within 3-5 business days.\n\n"
        + _SIGN_OFF,
        1,
        "employment verification letter\nproof of employment\nemployment letter\nverification letter\n"
        "letter confirming my employment\nsalary certificate\nneed a letter for visa\nneed a letter for bank",
    ),
    (
        "Resignation",
        "Resignation — how to submit",
        "Hi,\n\n"
        "We are sorry to hear you are leaving. To resign, please submit your formal resignation "
        "to your manager and to HR, stating your intended last working day, in line with the notice "
        "period in your employment agreement. HR will then share the offboarding checklist, "
        "exit interview details, and information on your final settlement.\n\n"
        + _SIGN_OFF,
        0,  # review-only: a human should acknowledge resignations personally
        "i want to resign\nsubmit my resignation\nhow do i resign\nresignation process\n"
        "resign from my role\nnotice period\nlast working day\nresignation letter",
    ),
    (
        "Leave",
        "Leave — how to request time off",
        "Hi,\n\n"
        "Thank you for your question. Leave requests should be submitted in advance through the "
        f"{config.PORTAL_NAME} and approved by your manager. Your current leave balance is shown "
        "on the same page. For extended or medical leave, please reply with the dates and HR will "
        "follow up with you directly.\n\n"
        + _SIGN_OFF,
        1,
        "how do i apply for leave\nrequest time off\nleave balance\nvacation request\n"
        "apply for leave\nhow many leave days\npto balance\nannual leave request",
    ),
    (
        "Onboarding",
        "Onboarding — first-day information",
        "Hi,\n\n"
        f"Welcome to {config.ORG_NAME}! Before your first day, please make sure you have returned "
        "your signed offer letter and submitted all required documents. Your manager and HR will "
        "send your first-day schedule, system access details, and orientation information "
        "shortly before your start date.\n\n"
        + _SIGN_OFF,
        1,
        "first day instructions\nwhat should i bring on my first day\nonboarding documents\n"
        "joining formalities\njoining date\nwhat happens on my first day\nnew joiner checklist",
    ),
    (
        "Benefits",
        "Benefits — enrollment window",
        "Hi,\n\n"
        "Thank you for your question. New employees can enroll in company benefits within the first "
        "30 days of joining; later changes are only possible during the annual open-enrollment "
        "period or after a qualifying life event. Full plan details are in the benefits guide on "
        f"the {config.PORTAL_NAME}.\n\n"
        + _SIGN_OFF,
        0,  # review-only: confirm plan specifics before replying
        "benefits enrollment\nenroll in benefits\nopen enrollment\nhealth insurance enrollment\n"
        "add my dependent\nqualifying life event",
    ),
]


def seed_templates_if_empty() -> None:
    """Insert any standard responses that aren't already present (idempotent by title)."""
    with get_conn() as conn:
        existing = {
            r["title"]
            for r in conn.execute("SELECT title FROM templates").fetchall()
        }
        now = _utc_now()
        to_add = [
            (cat, title, body, triggers, auto, now)
            for (cat, title, body, auto, triggers) in _SEED_TEMPLATES
            if title not in existing
        ]
        if to_add:
            conn.executemany(
                """
                INSERT INTO templates (category, title, body, trigger_phrases, auto_reply, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                to_add,
            )

        # Trigger phrases and the on/off flag are managed in code (this seed list) and
        # synced to every seed template on startup, so broadened matching + auto-reply
        # toggles ship with a deploy. Template BODY wording edited in the UI is preserved.
        synced = 0
        for cat, title, body, auto, triggers in _SEED_TEMPLATES:
            row = conn.execute(
                "SELECT id, trigger_phrases, auto_reply FROM templates WHERE title = ? ORDER BY id LIMIT 1",
                (title,),
            ).fetchone()
            if row is None:
                continue
            if (row["trigger_phrases"] or "") != triggers or int(row["auto_reply"] or 0) != auto:
                conn.execute(
                    "UPDATE templates SET trigger_phrases = ?, auto_reply = ?, updated_at = ? WHERE id = ?",
                    (triggers, auto, now, row["id"]),
                )
                synced += 1
        if synced:
            logger.info("templates: synced trigger_phrases/auto_reply for %d template(s)", synced)


def get_auto_reply_templates() -> list[dict]:
    """Return all auto-reply-enabled templates (for specific-phrase matching)."""
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT id, category, title, body, trigger_phrases, auto_reply FROM templates "
            "WHERE auto_reply = 1 ORDER BY id"
        ).fetchall()
    return [dict(r) for r in rows]


def init_db() -> None:
    with get_conn() as conn:
        conn.executescript(_CASES_SCHEMA_PG if USE_POSTGRES else _CASES_SCHEMA_SQLITE)
        if USE_POSTGRES:
            # Add columns missing in older schemas (idempotent via IF NOT EXISTS).
            for col, ddl in (
                ("mailbox", "TEXT"),
                ("quality_score", "DOUBLE PRECISION"),
                ("recommended_action", "TEXT"),
                ("retrieval_backend", "TEXT"),
                ("top_snippet_score", "DOUBLE PRECISION"),
                ("citation_count", "INTEGER"),
                ("risk_level", "TEXT"),
                ("inbound_body", "TEXT"),
                ("intent", "TEXT"),
            ):
                conn.execute(f"ALTER TABLE cases ADD COLUMN IF NOT EXISTS {col} {ddl}")
        else:
            cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(cases)").fetchall()
            }
            for col, ddl in (
                ("mailbox", "TEXT"),
                ("quality_score", "REAL"),
                ("recommended_action", "TEXT"),
                ("retrieval_backend", "TEXT"),
                ("top_snippet_score", "REAL"),
                ("citation_count", "INTEGER"),
                ("risk_level", "TEXT"),
                ("inbound_body", "TEXT"),
                ("intent", "TEXT"),
            ):
                if col not in cols:
                    conn.execute(f"ALTER TABLE cases ADD COLUMN {col} {ddl}")

        # trigger_phrases column (renamed from the original "triggers", which silently
        # dropped writes on the production Postgres instance).
        if USE_POSTGRES:
            conn.execute("ALTER TABLE templates ADD COLUMN IF NOT EXISTS trigger_phrases TEXT")
        else:
            tcols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(templates)").fetchall()
            }
            if "trigger_phrases" not in tcols:
                conn.execute("ALTER TABLE templates ADD COLUMN trigger_phrases TEXT")


def seed_demo_if_empty() -> None:
    with get_conn() as conn:
        n = conn.execute("SELECT COUNT(*) AS c FROM cases").fetchone()["c"]
        if n > 0:
            return
        now = _utc_now()
        sample_body_1 = (
            "Hi HR Team,\n\n"
            "I accepted my offer last week and submitted my joining documents. "
            "The portal still shows \"Documents Under Review\" after several days. "
            "Can you let me know how long onboarding typically takes and whether everything is on track?\n\n"
            "Thanks!\nEmployee"
        )
        samples = [
            (
                "demo-onboarding-1",
                config.HR_EMAIL,
                "Question about onboarding timeline",
                "employee@example.com",
                "thread-demo-1",
                "pending_review",
                0.42,
                0.38,
                "onboarding",
                "queue_for_review",
                "chroma",
                0.42,
                1,
                "low",
                "Hi there,\n\nThanks for reaching out about onboarding. New hires typically complete orientation within 2–5 business days of submitting all required documents. HR will confirm your specific status.\n\nBest,\nHR Team",
                sample_body_1,
                json.dumps(
                    [
                        {"source": "Employee Handbook.pdf", "score": 0.42, "excerpt": "New hires complete orientation within 2–5 business days."},
                    ]
                ),
                now,
                now,
            ),
        ]
        conn.executemany(
            """
            INSERT INTO cases (
                external_id, mailbox, subject, from_email, thread_id, status, confidence, quality_score,
                intent, recommended_action, retrieval_backend, top_snippet_score, citation_count, risk_level,
                draft_body, inbound_body, retrieved_snippets, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            samples,
        )


def audit(case_id: int, action: str, actor: str, details: dict | None = None) -> None:
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO audit_log (case_id, action, actor, details, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (case_id, action, actor, json.dumps(details or {}), _utc_now()),
        )
