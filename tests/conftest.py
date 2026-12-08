import pytest


@pytest.fixture(autouse=True)
def _no_metrics_db(monkeypatch):
    """Turn metrics are best-effort DB writes; tests must never reach a real database."""
    from talecraft import obs

    monkeypatch.setattr(obs, "persist_turn", lambda *a, **k: None)
