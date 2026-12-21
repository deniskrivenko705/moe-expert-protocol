"""Token accounting: счётчики, оверхед, cost per successful task."""

from __future__ import annotations

import pytest

from uea.routing.token_accounting import TokenAccounting


def test_counters_and_summary():
    acc = TokenAccounting()
    acc.add_request(100, 2, routing_overhead=0, expert_activated=True, success=True)
    acc.add_request(50, 1, routing_overhead=0, expert_activated=False, success=False)
    s = acc.summary()
    assert s["requests"] == 2
    assert s["input_tokens"] == 150 and s["output_tokens"] == 3
    assert s["total_tokens"] == 153
    assert s["routing_overhead_pct"] == 0.0
    assert s["expert_activation_share_pct"] == round(100 * 100 / 150, 4)
    assert s["success_rate"] == 0.5
    assert s["cost_units_per_successful_task"] == round(153 / 1, 4)


def test_overhead_pct_nonzero():
    acc = TokenAccounting()
    acc.add_request(100, 1, routing_overhead=10, expert_activated=False, success=True)
    assert acc.summary()["routing_overhead_pct"] == 10.0


def test_negative_counters_rejected():
    acc = TokenAccounting()
    with pytest.raises(ValueError):
        acc.add_request(-5)


def test_cost_per_success_improves_with_success_rate():
    low = TokenAccounting()
    for _ in range(10):
        low.add_request(20, 1, 0, False, success=False)
    low.add_request(20, 1, 0, False, success=True)
    high = TokenAccounting()
    for _ in range(10):
        high.add_request(20, 1, 0, True, success=True)
    assert high.summary()["cost_units_per_successful_task"] < low.summary()["cost_units_per_successful_task"]
