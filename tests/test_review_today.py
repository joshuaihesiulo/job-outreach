from tools import db
from tools.review_today import decide, render, waiting_rows


def _conn(tmp_path):
    conn = db.connect(tmp_path / "t.db")
    db.init_schema(conn)
    conn.execute("INSERT INTO jobs (content_hash, source, source_url, company, title, body) "
                 "VALUES ('h', 'x', 'http://j', 'Acme <b>', 'AI Engineer', 'body')")
    conn.execute("INSERT INTO outbox (job_id, client, to_email, subject, body, cv_path, status) "
                 "VALUES (1, 'joshua', 'a@acme.com', 'Hi', 'Dear <script>', 'out/cvs/x.pdf', 'queued')")
    conn.commit()
    return conn


def test_approve_and_skip(tmp_path):
    conn = _conn(tmp_path)
    assert decide(conn, 1, "approve")
    assert conn.execute("SELECT status FROM outbox").fetchone()[0] == "approved"
    assert decide(conn, 1, "skip")
    assert conn.execute("SELECT status FROM outbox").fetchone()[0] == "rejected"
    assert not decide(conn, 1, "approve")      # rejected rows cannot be approved
    assert waiting_rows(conn, "joshua") == []


def test_render_escapes_html_and_carries_token(tmp_path):
    conn = _conn(tmp_path)
    page = render(waiting_rows(conn, "joshua"), "TOK")
    assert "<script>" not in page and "&lt;script&gt;" in page
    assert "Acme &lt;b&gt;" in page and 'value="TOK"' in page


def test_sent_rows_are_never_listed(tmp_path):
    conn = _conn(tmp_path)
    conn.execute("UPDATE outbox SET status = 'sent'")
    conn.commit()
    assert waiting_rows(conn, None) == []
    assert not decide(conn, 1, "skip")
