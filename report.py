"""Агрегированные отчёты по событиям телеметрии: fallback rate, latency,
токены, cost per successful task, статистика по экспертам.
"""

from __future__ import annotations

import numpy as np

from uea.telemetry.events import read_events


def aggregate(events_path) -> dict:
    events, bad = read_events(events_path)
    if not events:
        return {"n_events": 0, "bad_lines": bad, "note": "нет событий телеметрии"}

    n = len(events)
    lat = np.array([float(e.get("latency_ms", 0.0)) for e in events])
    fallbacks = sum(1 for e in events if e.get("fallback"))
    errors = sum(1 for e in events if e.get("error"))
    scores = [float(e.get("router_score", 0.0)) for e in events]
    tokens_in = sum(int(e.get("tokens_in", 0) or 0) for e in events)
    tokens_out = sum(int(e.get("tokens_out", 0) or 0) for e in events)
    overhead = sum(int((e.get("meta") or {}).get("routing_overhead_tokens", 0)) for e in events)
    successes = [e for e in events if e.get("success") is not None]
    per_expert: dict[str, int] = {}
    for e in events:
        key = e.get("expert_id") or "host(fallback)"
        per_expert[key] = per_expert.get(key, 0) + 1

    success_rate = (sum(1 for e in successes if e["success"]) / len(successes)) if successes else None
    cost = ((tokens_in + tokens_out) / max(1, sum(1 for e in successes if e["success"]))) if successes else None

    return {
        "n_events": n,
        "bad_lines": bad,
        "fallback_rate": round(fallbacks / n, 4),
        "error_count": errors,
        "latency_ms_p50": round(float(np.percentile(lat, 50)), 3),
        "latency_ms_p95": round(float(np.percentile(lat, 95)), 3),
        "mean_router_score": round(float(np.mean(scores)), 4),
        "success_rate": round(success_rate, 4) if success_rate is not None else None,
        "tokens": {
            "in": tokens_in,
            "out": tokens_out,
            "total": tokens_in + tokens_out,
            "routing_overhead": overhead,
            "routing_overhead_pct": round(100.0 * overhead / tokens_in, 4) if tokens_in else 0.0,
        },
        "per_expert": dict(sorted(per_expert.items(), key=lambda kv: -kv[1])),
        "cost_units_per_successful_task": round(cost, 4) if cost is not None else None,
    }
