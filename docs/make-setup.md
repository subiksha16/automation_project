# Connecting your mailbox with Make.com

HR Mailbot never touches Gmail directly. Make.com watches your inbox, calls the API, and sends replies. Two scenarios are needed.

## Before you start
- A public HTTPS URL for the app (for local testing, use `ngrok http 8080`).
- `APP_API_KEY` and `MAKE_CALLBACK_SECRET` from your `.env`.

## Scenario 1 — inbound (Gmail → API)
1. In Make: **Create scenario → … → Import Blueprint** and choose `docs/make_scenario_inbound.json`.
2. Re-link the Gmail connection on each module and sign in with the HR mailbox.
3. In the HTTP module set the URL to `https://<your-host>/api/process-email` and the `x-api-key` header to your `APP_API_KEY`.
4. Replace `YOUR_HR_MAILBOX@example.com` in the JSON body with your mailbox address.
5. Schedule it (every 15 min while testing, every minute when live).

The API responds with `recommended_action`:
- `auto_reply` — send `draft_body` as a reply (only when auto-reply is enabled and rules allow it).
- `queue_for_review` — create a Gmail draft (optional) and let a human approve it in the console.
- `ignore` — automated or internal sender; do nothing.

## Scenario 2 — approved replies (console → Gmail)
When a reviewer clicks **Approve** in the console, the app POSTs the case to a Make webhook.
1. New scenario → **Webhooks → Custom webhook**; copy its URL.
2. Put it in `.env` as `MAKE_APPROVED_WEBHOOK_URL` and restart the app.
3. Add **Gmail → Reply to an Email**: message ID `{{replace(1.external_id; "gmail-"; "")}}`, to `{{1.from_email}}`, subject `Re: {{1.subject}}`, body `{{1.draft_body}}`.
4. Optionally verify the `X-Callback-Signature` header (HMAC-SHA256 with `MAKE_CALLBACK_SECRET`).

## Testing safely
1. Keep `DISABLE_AUTO_REPLY=true`. Everything lands in the review queue.
2. From another account, email your HR mailbox "How do I download my payslip?".
3. Open the console, check the draft, approve, and confirm the reply arrives.
4. Enable auto-reply only after you trust the templates.

Duplicate `external_id` values return `409`, which is safe to ignore in Make.
