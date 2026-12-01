"""Organisation-level settings, read from environment variables.

Everything that makes this assistant "yours" (company name, HR mailbox, links in the
reply footer) lives here so nothing is hardcoded in the pipeline, templates or UI.
"""
from __future__ import annotations

import os


def _env(name: str, default: str = "") -> str:
    return (os.getenv(name) or default).strip()


ORG_NAME = _env("ORG_NAME", "Your Company")
HR_TEAM_NAME = _env("HR_TEAM_NAME", "HR Team")
# The shared HR mailbox. Also used as the default "actor" in the audit log.
HR_EMAIL = _env("HR_EMAIL", "hr@example.com")
# Optional employee self-service portal / helpdesk and FAQ page, mentioned in replies.
PORTAL_NAME = _env("PORTAL_NAME", "HR portal")
FAQ_URL = _env("FAQ_URL")
# Mail from these domains is treated as internal and never auto-answered.
# Comma-separated, e.g. "example.com,example.org". Defaults to the HR_EMAIL domain.
INTERNAL_DOMAINS = tuple(
    d.strip().lower().lstrip("@")
    for d in (_env("INTERNAL_DOMAINS") or HR_EMAIL.split("@")[-1]).split(",")
    if d.strip()
)
SESSION_COOKIE = "hrmailbot_session"
APP_TITLE = "HR Mailbot"
