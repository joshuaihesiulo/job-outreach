"""One-screen review of today's drafts, for non-technical users: replaces review.py by hand.

Usage:  python tools/review_today.py [--client joshua] [--no-browser]

.env variables: SUPABASE_DB_URL (optional; same database as the pipeline, SQLite otherwise).
Files:  outbox + jobs tables; the tailored CVs under out/cvs/.
State:  Approve -> outbox.status 'approved'; Skip -> 'rejected' (same transitions as review.py).
        Nothing is sent from here. After approving, the send step (Claude session via Composio) sends them.
Output: opens a page on http://127.0.0.1:<random port>, shown in plain language: who the email goes to,
        the company and role, the full text and the CV. Press "Finish" (or Ctrl+C) to stop the server.

Safety: the server listens on localhost only and every button carries a random token, so a
web page you happen to visit cannot approve drafts for you.
"""
import argparse
import html
import secrets
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

from tools import db  # noqa: E402
from tools.review import APPROVABLE, REJECTABLE, _transition  # noqa: E402

WAITING = ("queued", "held", "approved", "send_failed")


def waiting_rows(conn, client: str | None) -> list[dict]:
    sql = ("SELECT o.id, o.status, o.to_email, o.subject, o.body, o.cv_path, o.error, "
           "j.company, j.title, j.source_url FROM outbox o JOIN jobs j ON j.id = o.job_id "
           f"WHERE o.status IN ({','.join('?' * len(WAITING))})")
    params: list = list(WAITING)
    if client:
        sql, params = sql + " AND o.client = ?", params + [client]
    return [dict(r) for r in conn.execute(sql + " ORDER BY o.created_at, o.id", params).fetchall()]


def decide(conn, outbox_id: int, action: str) -> bool:
    if action == "approve":
        return _transition(conn, outbox_id, APPROVABLE, "approved")
    if action == "skip":
        return _transition(conn, outbox_id, REJECTABLE, "rejected")
    return False


_STATUS_TEXT = {"queued": "Waiting for your decision", "held": "Needs a second look",
                "approved": "Approved: ready to send", "send_failed": "Failed last time"}


def render(rows: list[dict], token: str) -> str:
    esc = html.escape
    cards = []
    for r in rows:
        buttons = ""
        if r["status"] != "approved":
            buttons += '<button name="a" value="approve">Approve</button>'
        buttons += '<button name="a" value="skip" class="skip">Skip</button>'
        note = f'<p class="note">{esc(r["error"])}</p>' if r["error"] else ""
        cards.append(
            f'<form method="post" class="card"><input type="hidden" name="t" value="{token}">'
            f'<input type="hidden" name="id" value="{r["id"]}">'
            f'<h2>{esc(r["title"])} <span>at {esc(r["company"] or "unknown company")}</span></h2>'
            f'<p class="meta">To: <b>{esc(r["to_email"])}</b> &middot; {_STATUS_TEXT.get(r["status"], r["status"])}'
            f' &middot; <a href="{esc(r["source_url"])}" target="_blank" rel="noopener">view the job</a>'
            f' &middot; CV: {esc(Path(r["cv_path"] or "none").name)}</p>{note}'
            f'<p><b>Subject:</b> {esc(r["subject"])}</p><pre>{esc(r["body"])}</pre>'
            f'<div class="row">{buttons}</div></form>')
    body = "".join(cards) or "<p>Nothing is waiting for review. Come back after the next run.</p>"
    return ("<!doctype html><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'>"
            "<title>Today's drafts</title><style>body{font:16px system-ui;max-width:760px;margin:2em auto;padding:0 1em}"
            ".card{border:1px solid #ccc;border-radius:10px;padding:1em;margin:1em 0}h2{margin:0;font-size:1.1em}"
            "h2 span{font-weight:400;color:#555}pre{white-space:pre-wrap;background:#f6f6f6;padding:.8em;border-radius:6px}"
            ".meta,.note{color:#555;font-size:.9em}.note{color:#a00}button{font-size:1em;padding:.5em 1.2em;margin-right:.6em;"
            "border:0;border-radius:6px;background:#1a7f37;color:#fff;cursor:pointer}.skip{background:#999}</style>"
            f"<h1>Today's drafts ({len(rows)})</h1><p>Approve the ones you like. Skipped drafts are never sent. "
            "Nothing goes out from this page: approved drafts are sent in the next send step.</p>"
            f"{body}<form method=post><input type=hidden name=t value={token}>"
            "<button name=a value=finish>Finish</button></form>")


def make_handler(conn, client: str | None, token: str, done: threading.Event):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # keep the terminal quiet
            pass

        def _page(self, text: str, status: int = 200):
            data = text.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self._page(render(waiting_rows(conn, client), token))

        def do_POST(self):
            size = int(self.headers.get("Content-Length") or 0)
            form = {k: v[0] for k, v in parse_qs(self.rfile.read(size).decode("utf-8")).items()}
            if not secrets.compare_digest(form.get("t", ""), token):
                return self._page("Not allowed.", 403)
            if form.get("a") == "finish":
                self._page("<p>All done. You can close this tab.</p>")
                done.set()
                return
            if form.get("id", "").isdigit():
                decide(conn, int(form["id"]), form.get("a", ""))
            self._page(render(waiting_rows(conn, client), token))

    return Handler


def main(argv: list[str] | None = None) -> int:
    load_dotenv(ROOT / ".env")
    ap = argparse.ArgumentParser(description="Review today's drafts in your browser.")
    ap.add_argument("--client", default=None)
    ap.add_argument("--db", default=str(ROOT / "data" / "jobs.db"))
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args(argv)
    conn = db.connect(Path(args.db))
    db.init_schema(conn)
    token, done = secrets.token_urlsafe(16), threading.Event()
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(conn, args.client, token, done))
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"Review page: {url}  (press Finish in the page, or Ctrl+C, when done)")
    threading.Thread(target=server.serve_forever, daemon=True).start()
    if not args.no_browser:
        webbrowser.open(url)
    try:
        done.wait()
    except KeyboardInterrupt:
        pass
    server.shutdown()
    conn.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
