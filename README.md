# HR Mailbot

An HR inbox assistant. It reads incoming employee emails, classifies them, checks for sensitive topics, answers from your approved templates or from your HR policy documents (RAG), and puts every draft in a review console where a person approves it before it is sent.

```
Gmail → Make.com → /api/process-email → clean → classify → risk check
                                          ├─ template match → template reply
                                          └─ no match → retrieve policy (Pinecone/Chroma) → Gemini draft
                                      → review queue (or auto-send) → Make.com → Gmail
```

## Features
- Category classification (payroll, leave, onboarding, resignation, benefits, …), editable in `app/pipeline.py`
- Reply templates with trigger phrases, managed in the web console
- Policy retrieval from your own documents, with drafts that cite sources
- Risk gate: legal, medical and harassment topics always go to a human
- Review console: queue, edit draft, approve, audit log, metrics
- Safe by default: nothing auto-sends until you set `DISABLE_AUTO_REPLY=false`

## Quick start
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # fill in ORG_NAME, HR_EMAIL, GEMINI_API_KEY, APP_API_KEY, DASHBOARD_PASSWORD, SESSION_SECRET
python ingest.py            # index knowledge_base/ (Pinecone if keys are set, otherwise local Chroma)
uvicorn app.main:app --reload --port 8080
```
Open http://127.0.0.1:8080 and sign in with `DASHBOARD_USER` / `DASHBOARD_PASSWORD`.

## Make it yours
1. Set your organisation details in `.env` (`ORG_NAME`, `HR_EMAIL`, `INTERNAL_DOMAINS`, …).
2. Replace the sample policies in `knowledge_base/kb_ingest/` (or add PDF/DOCX files to `knowledge_base/documents/`) and re-run `python ingest.py`.
3. Edit reply templates on the console's Templates page. Starter templates live in `app/db.py`.
4. Adjust categories and keywords in `app/pipeline.py`.

## Connect your mailbox
See [docs/make-setup.md](docs/make-setup.md). The app exposes `POST /api/process-email` (header `x-api-key`) and calls `MAKE_APPROVED_WEBHOOK_URL` when a reply is approved.

## Docker
```bash
docker build -t hr-mailbot .
docker run -p 8080:8080 --env-file .env -v hr_data:/data hr-mailbot
```

## Tests
```bash
pip install pytest httpx
pytest
```

## Layout
```
app/            FastAPI app (main.py routes, pipeline.py, db.py, config.py, templates/, static/)
ingest.py       Builds the vector index from knowledge_base/
knowledge_base/ Sample policies and drop folder for your documents
docs/           Make.com setup guide and blueprint
tests/          Tests
```
