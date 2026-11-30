"""Chunk store unit tests (no Postgres)."""

from talecraft.retrieval import store


class FakeConn:
    def __init__(self, calls: list[str]):
        self.calls = calls

    def execute(self, sql, *args, **kwargs):
        self.calls.append(f"execute:{sql}")

    def commit(self):
        self.calls.append("commit")


def test_get_conn_creates_extension_before_register_vector(monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(store, "_conninfo", lambda: "postgresql://fake")
    monkeypatch.setattr(store.psycopg, "connect", lambda _: FakeConn(calls))
    monkeypatch.setattr(store, "register_vector", lambda _: calls.append("register_vector"))

    store.get_conn()

    assert calls == [
        "execute:CREATE EXTENSION IF NOT EXISTS vector",
        "commit",
        "register_vector",
    ]
