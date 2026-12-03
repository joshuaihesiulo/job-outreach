import pytest

from tools import db, llm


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


@pytest.fixture(autouse=True)
def _no_live_llm_calls(monkeypatch):
    """Every test module inherits this: the default LLM transport raises, so no test can make a
    real provider call. Tests must inject a transport."""
    def no_live_calls(*args, **kwargs):
        raise RuntimeError("test tried to make a live provider call; inject a transport")
    monkeypatch.setattr(llm, "_default_transport", no_live_calls)


@pytest.fixture(autouse=True)
def _no_cloud_db(monkeypatch):
    """.env may hold SUPABASE_DB_URL (llm.py loads .env on import); no test may reach Supabase."""
    monkeypatch.delenv("SUPABASE_DB_URL", raising=False)
