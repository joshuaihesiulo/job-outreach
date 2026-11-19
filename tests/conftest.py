import pytest

from tools import db


@pytest.fixture(autouse=True)
def _close_db_connections(monkeypatch):
    """Close every sqlite connection a test opens via db.connect, so none is left for the
    garbage collector (an unclosed connection surfaces as a ResourceWarning in whichever
    unrelated test happens to run when it is collected)."""
    opened = []
    real = db.connect

    def tracking(*args, **kwargs):
        conn = real(*args, **kwargs)
        opened.append(conn)
        return conn

    monkeypatch.setattr(db, "connect", tracking)
    yield
    for conn in opened:
        conn.close()
