"""Observability unit tests (no Postgres, no LLM)."""

from talecraft import obs
from talecraft.llm.client import Usage


def test_spans_attach_to_current_turn():
    trace = obs.start_turn("sess-1", "look around")
    with obs.observe_stage("intent") as span:
        span.set_usage(Usage(input_tokens=10, output_tokens=5, duration_ms=42.0, model="m"))
    with obs.observe_stage("gm"):
        pass
    assert [s.stage for s in trace.spans] == ["intent", "gm"]
    assert trace.spans[0].input_tokens == 10
    assert trace.spans[0].model == "m"
    assert trace.total_ms >= 0
    d = trace.as_dict()
    assert {s["stage"] for s in d["spans"]} == {"intent", "gm"}


def test_observe_stage_without_turn_is_noop():
    obs._current.set(None)
    with obs.observe_stage("orphan") as span:
        pass
    assert span.duration_ms >= 0  # no crash, nothing recorded


def test_usage_tokens_per_second():
    assert Usage(output_tokens=50, duration_ms=1000).tokens_per_second == 50
    assert Usage().tokens_per_second == 0
