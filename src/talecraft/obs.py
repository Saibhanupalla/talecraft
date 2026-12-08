"""Per-turn observability (Phase 6).

Every engine stage (intent, retrieval+GM, cast, chronicler) is timed with a
span; LLM token usage is attached to the span. A turn's spans are:
- returned with the engine result (REPL debug view, voice server timing frames)
- persisted to the ``turn_metrics`` table for the `talecraft stats` dashboard
- exported to Langfuse when LANGFUSE_* keys are configured (optional)

Local models cost time rather than dollars, so the "cost" dashboard reports
latency percentiles and token throughput per stage.
"""

import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field
from typing import Any

from talecraft.config import settings


@dataclass
class StageSpan:
    stage: str
    duration_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    model: str = ""

    def set_usage(self, usage: Any) -> None:
        if usage is None:
            return
        self.input_tokens = getattr(usage, "input_tokens", 0)
        self.output_tokens = getattr(usage, "output_tokens", 0)
        self.model = getattr(usage, "model", "")


@dataclass
class TurnTrace:
    session_id: str = ""
    player_input: str = ""
    spans: list[StageSpan] = field(default_factory=list)
    started_at: float = field(default_factory=time.time)

    @property
    def total_ms(self) -> float:
        return sum(s.duration_ms for s in self.spans)

    def as_dict(self) -> dict[str, Any]:
        return {
            "total_ms": round(self.total_ms, 1),
            "spans": [asdict(s) for s in self.spans],
        }


_current: ContextVar[TurnTrace | None] = ContextVar("talecraft_turn_trace", default=None)


def current() -> TurnTrace | None:
    return _current.get()


def start_turn(session_id: str, player_input: str) -> TurnTrace:
    trace = TurnTrace(session_id=session_id, player_input=player_input)
    _current.set(trace)
    return trace


@contextmanager
def observe_stage(stage: str):
    """Time a stage; the yielded span accepts LLM usage via ``set_usage``."""
    span = StageSpan(stage=stage)
    t0 = time.perf_counter()
    try:
        yield span
    finally:
        span.duration_ms = (time.perf_counter() - t0) * 1000
        trace = _current.get()
        if trace is not None:
            trace.spans.append(span)


def end_turn(
    trace: TurnTrace, *, speaker: str, output_text: str, persist: bool = True
) -> None:
    """Persist the trace (best-effort) and export to Langfuse if configured.

    The voice server passes ``persist=False`` and calls ``persist_turn`` itself once the
    first audio has been sent, so client-facing latency is stored with the stage spans.
    """
    _current.set(None)
    if persist:
        persist_turn(trace)
    _export_langfuse(trace, speaker=speaker, output_text=output_text)


def abandon_turn() -> None:
    _current.set(None)


# ---------------------------------------------------------------------------
# Postgres persistence for the stats dashboard
# ---------------------------------------------------------------------------

METRICS_SCHEMA = """
CREATE TABLE IF NOT EXISTS turn_metrics (
    id BIGSERIAL PRIMARY KEY,
    session_id TEXT NOT NULL,
    total_ms REAL NOT NULL,
    spans JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
ALTER TABLE turn_metrics ADD COLUMN IF NOT EXISTS eos_to_first_audio_ms REAL;
ALTER TABLE turn_metrics ADD COLUMN IF NOT EXISTS first_line_ms REAL;
"""


def persist_turn(
    trace: TurnTrace,
    *,
    eos_to_first_audio_ms: float | None = None,
    first_line_ms: float | None = None,
) -> None:
    if not trace.spans and eos_to_first_audio_ms is None and first_line_ms is None:
        return
    try:
        import json

        from talecraft.retrieval.store import get_conn

        with get_conn() as conn:
            conn.execute(METRICS_SCHEMA)
            conn.execute(
                "INSERT INTO turn_metrics (session_id, total_ms, spans, "
                "eos_to_first_audio_ms, first_line_ms) VALUES (%s, %s, %s, %s, %s)",
                (
                    trace.session_id,
                    trace.total_ms,
                    json.dumps([asdict(s) for s in trace.spans]),
                    eos_to_first_audio_ms,
                    first_line_ms,
                ),
            )
    except Exception:  # noqa: BLE001 - metrics must never break a turn
        pass


def session_stats(session_id: str | None = None) -> dict[str, Any]:
    """Aggregate stage latency/throughput for the stats dashboard."""
    from talecraft.retrieval.store import get_conn

    where = "WHERE session_id = %s" if session_id else ""
    params = (session_id,) if session_id else ()
    with get_conn() as conn, conn.cursor() as cur:
        cur.execute(METRICS_SCHEMA)
        cur.execute(
            f"""
            SELECT span->>'stage' AS stage,
                   count(*) AS calls,
                   avg((span->>'duration_ms')::real) AS avg_ms,
                   percentile_cont(0.95) WITHIN GROUP
                       (ORDER BY (span->>'duration_ms')::real) AS p95_ms,
                   sum((span->>'input_tokens')::int) AS input_tokens,
                   sum((span->>'output_tokens')::int) AS output_tokens
            FROM turn_metrics, jsonb_array_elements(spans) AS span
            {where}
            GROUP BY 1 ORDER BY 3 DESC
            """,
            params,
        )
        stages = [
            {
                "stage": r[0],
                "calls": r[1],
                "avg_ms": round(r[2], 1),
                "p95_ms": round(r[3], 1),
                "input_tokens": r[4],
                "output_tokens": r[5],
            }
            for r in cur.fetchall()
        ]
        cur.execute(
            f"SELECT count(*), coalesce(avg(total_ms), 0), "
            f"coalesce(percentile_cont(0.95) WITHIN GROUP (ORDER BY total_ms), 0) "
            f"FROM turn_metrics {where}",
            params,
        )
        turns, avg_total, p95_total = cur.fetchone()
        latency: dict[str, dict[str, float | int]] = {}
        for column in ("eos_to_first_audio_ms", "first_line_ms"):
            cur.execute(
                f"SELECT count({column}), "
                f"percentile_cont(0.5) WITHIN GROUP (ORDER BY {column}), "
                f"percentile_cont(0.95) WITHIN GROUP (ORDER BY {column}) "
                f"FROM turn_metrics {where}",
                params,
            )
            n, p50, p95 = cur.fetchone()
            latency[column] = {
                "n": n,
                "p50_ms": round(p50 or 0, 1),
                "p95_ms": round(p95 or 0, 1),
            }
    return {
        "turns": turns,
        "avg_turn_ms": round(avg_total, 1),
        "p95_turn_ms": round(p95_total, 1),
        "stages": stages,
        "latency": latency,
    }


# ---------------------------------------------------------------------------
# Optional Langfuse export
# ---------------------------------------------------------------------------

_langfuse: Any = None
_langfuse_checked = False


def _get_langfuse() -> Any:
    global _langfuse, _langfuse_checked
    if _langfuse_checked:
        return _langfuse
    _langfuse_checked = True
    cfg = settings()
    if not (cfg.langfuse_public_key and cfg.langfuse_secret_key):
        return None
    try:
        from langfuse import Langfuse

        _langfuse = Langfuse(
            public_key=cfg.langfuse_public_key,
            secret_key=cfg.langfuse_secret_key,
            host=cfg.langfuse_host,
        )
    except ImportError:
        _langfuse = None
    return _langfuse


def _export_langfuse(trace: TurnTrace, *, speaker: str, output_text: str) -> None:
    lf = _get_langfuse()
    if lf is None:
        return
    try:
        root = lf.trace(
            name="talecraft-turn",
            session_id=trace.session_id,
            input=trace.player_input,
            output=f"{speaker}: {output_text}",
        )
        offset = trace.started_at
        for span in trace.spans:
            import datetime as dt

            start = dt.datetime.fromtimestamp(offset, tz=dt.UTC)
            end = dt.datetime.fromtimestamp(offset + span.duration_ms / 1000, tz=dt.UTC)
            root.generation(
                name=span.stage,
                model=span.model or None,
                start_time=start,
                end_time=end,
                usage_details={
                    "input": span.input_tokens,
                    "output": span.output_tokens,
                },
            )
            offset += span.duration_ms / 1000
        lf.flush()
    except Exception:  # noqa: BLE001 - tracing must never break a turn
        pass
