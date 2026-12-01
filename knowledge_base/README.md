# Knowledge base

Two ways to feed the assistant. Both are picked up by `python ingest.py`.

- `kb_ingest/*.md` — Markdown policy documents with a small frontmatter block (`doc_id`, `title`, `topics`).
- `documents/` — drop PDF or DOCX files here (handbooks, FAQs).

The files in `kb_ingest/` are **sample policies**. Replace them with your organisation's real policies before using the assistant on real mail. The assistant only states policy facts that appear in these documents.
