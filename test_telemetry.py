"""Телеметрия: события по схеме, writer, отчёт, граф ошибок."""

from __future__ import annotations

import pytest

from uea.errors import SchemaError
from uea.telemetry.error_graph import ErrorGraph
from uea.telemetry.events import TelemetryWriter, make_event, read_events, validate_event
from uea.telemetry.report import aggregate


CKS = "sha256:" + "b" * 64


def _events():
    return [
        make_event("t1", 0, "exp-a", 0.95, 1, 1.0, fallback=False, checksum=CKS, tokens_in=10, tokens_out=1, success=True, meta={"routing_overhead_tokens": 0}),
        make_event("t2", 1, None, 0.30, 1, 2.0, fallback=True, checksum=CKS, tokens_in=20, tokens_out=1, success=True, meta={"routing_overhead_tokens": 0}),
        make_event("t3", 2, "exp-a", 0.99, 1, 3.0, fallback=False, checksum=CKS, tokens_in=30, tokens_out=1, success=False, meta={"routing_overhead_tokens": 0}),
    ]


def test_event_validates_against_schema():
    for e in _events():
        assert validate_event(e) == []


def test_writer_rejects_invalid_event(tmp_path):
    with TelemetryWriter(tmp_path / "ev.jsonl") as w:
        w.write(_events()[0])
        bad = _events()[1]
        bad["budget"] = "not-an-int"
        with pytest.raises(SchemaError):
            w.write(bad)


def test_read_events_counts_bad_lines(tmp_path):
    p = tmp_path / "ev.jsonl"
    with TelemetryWriter(p) as w:
        for e in _events():
            w.write(e)
    p.write_text(p.read_text(encoding="utf-8") + "not json\n{bad\n", encoding="utf-8")
    events, bad = read_events(p)
    assert len(events) == 3 and bad == 2


def test_aggregate_report(tmp_path):
    p = tmp_path / "ev.jsonl"
    with TelemetryWriter(p) as w:
        for e in _events():
            w.write(e)
    rep = aggregate(p)
    assert rep["n_events"] == 3
    assert rep["fallback_rate"] == round(1 / 3, 4)
    assert rep["error_count"] == 0
    assert rep["tokens"]["in"] == 60 and rep["tokens"]["total"] == 63
    assert rep["success_rate"] == round(2 / 3, 4)
    assert rep["cost_units_per_successful_task"] == round(63 / 2, 4)
    assert rep["per_expert"]["exp-a"] == 2 and rep["per_expert"]["host(fallback)"] == 1
    assert rep["latency_ms_p50"] == pytest.approx(2.0)


def test_aggregate_empty(tmp_path):
    rep = aggregate(tmp_path / "missing.jsonl")
    assert rep["n_events"] == 0


def test_error_graph_summary():
    g = ErrorGraph.from_events(_events())
    s = g.summary()
    assert s["nodes"] >= 4  # t1..t3 + exp-a
    assert s["edges"] == 1  # только t2-fallback
    assert s["top_causes"][0]["cause"] == "fallback"
    assert s["has_cycles"] is False


def test_error_graph_detects_cycles():
    g = ErrorGraph()
    g.add_event(_events()[0])
    g._edges.append(("task-x", "exp-a", "loop"))
    g._edges.append(("exp-a", "task-x", "loop"))
    g._nodes.setdefault("task-x", {"type": "task"})
    assert g.summary()["has_cycles"] is True
