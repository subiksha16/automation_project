import os
import uuid
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ["SQLITE_DIR"] = str(Path(__file__).resolve().parent / ".tmp")
os.environ["TEMPLATE_ONLY"] = "true"
os.environ["APP_API_KEY"] = "test-key"
os.environ["DASHBOARD_PASSWORD"] = "pw"
os.environ["SESSION_SECRET"] = "secret"
os.environ["HR_EMAIL"] = "hr@acme.com"

from app import pipeline  # noqa: E402


def test_classifies_payroll():
    assert pipeline.classify_category("Payslip", "Where can I find my payslip?") == ("Payroll", True)


def test_default_category():
    assert pipeline.classify_category("Hello", "Just saying hi")[0] == "HR-Inbox"


def test_legal_threat_is_high_risk():
    level, reasons = pipeline.detect_risk_flags("Complaint", "I will contact my attorney")
    assert level == "high" and "legal_threat" in reasons


def test_template_match():
    templates = [{"title": "t", "trigger_phrases": "payslip\ndownload my payslip"}]
    tpl, score = pipeline.match_template("Payslip", "How do I download my payslip?", templates)
    assert tpl is not None and score >= 2


def test_process_email_api_skips_internal_sender():
    from fastapi.testclient import TestClient
    from app.main import app

    with TestClient(app) as client:
        r = client.post(
            "/api/process-email",
            headers={"x-api-key": "test-key"},
            json={"external_id": "t1", "mailbox": "hr@acme.com", "subject": "x",
                  "from": "bot@acme.com", "body": "hello"},
        )
        assert r.status_code == 200 and r.json()["skipped"] is True


def test_process_email_api_creates_case():
    from fastapi.testclient import TestClient
    from app.main import app

    with TestClient(app) as client:
        r = client.post(
            "/api/process-email",
            headers={"x-api-key": "test-key"},
            json={"external_id": f"t2-{uuid.uuid4().hex}", "mailbox": "hr@acme.com", "subject": "Payslip",
                  "from": "emp@gmail.com", "body": "How do I download my payslip?"},
        )
        assert r.status_code == 200
        assert r.json()["recommended_action"] == "queue_for_review"  # auto-reply is off by default
