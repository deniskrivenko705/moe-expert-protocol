"""Бенчмарк и приёмочные критерии MVP: воспроизводимость и пороги."""

from __future__ import annotations

import pytest

from uea.bench.acceptance import evaluate_acceptance
from uea.bench.benchmark import run_benchmark
from uea.bench.tasks import build_data


@pytest.fixture(scope="module")
def first_report(demo_env, tmp_path_factory):
    out = tmp_path_factory.mktemp("bench1")
    return run_benchmark(demo_env["host"], demo_env["package"], build_data(13), seed=13, out_dir=out)


def test_acceptance_all_pass(first_report):
    assert first_report["acceptance_all_pass"], first_report["acceptance"]
    for entry in first_report["acceptance"]:
        assert entry["pass"], entry


def test_quality_thresholds(first_report):
    q = first_report["quality"]
    assert q["domain_gain_pp"] >= 10.0
    assert q["general_degradation_pp"] <= 2.0
    assert q["routing_accuracy"] >= 0.85
    assert q["token_overhead_pct"] <= 10.0
    assert q["fallback_rate_general"] >= 0.999


def test_domain_and_general_direction(first_report):
    q = first_report["quality"]
    assert q["domain_accuracy_system"] > q["domain_accuracy_host"]
    assert q["general_accuracy_system"] == pytest.approx(q["general_accuracy_host"])
    assert q["general_accuracy_host"] > 0.8


def test_cost_reduction(first_report):
    c = first_report["cost"]
    assert c["system_cost_per_successful_task"] < c["host_cost_per_successful_task"]
    assert c["reduction_pct"] > 20.0


def test_token_accounting_overhead_zero(first_report):
    ta = first_report["token_accounting"]["system"]
    assert ta["routing_overhead_tokens"] == 0
    assert ta["routing_overhead_pct"] == 0.0
    assert ta["expert_activation_tokens"] > 0
    assert ta["requests"] == len(build_data(13).domain_test) + len(build_data(13).general_test)


def test_routing_counts_full_accounting(first_report):
    """Ревизия MVP, приоритет 1: полный учёт потоков маршрутизации."""
    rc = first_report["routing_counts"]
    n_dom = len(build_data(13).domain_test)
    n_gen = len(build_data(13).general_test)
    assert rc["domain_total"] == n_dom and rc["general_total"] == n_gen
    assert rc["general_routed_to_expert"] == 0          # mask-роутер не пускает general
    assert rc["general_fallback"] == n_gen
    assert rc["domain_routed_to_expert"] > 0
    assert rc["domain_routed_to_host"] == 0
    assert rc["tokens_expert"] > 0 and rc["tokens_host"] > 0
    assert rc["tokens_routing"] == 0                     # свойство mask-роутера (Phase 2: SLM)
    assert rc["general_degradation_on_routed"] is None  # пустое маршрутизированное подмножество
    ta = first_report["token_accounting"]["system"]
    assert ta["tokens_expert"] == rc["tokens_expert"]
    assert ta["tokens_host"] == rc["tokens_host"]
    assert ta["tokens_routing"] == rc["tokens_routing"]


def test_ood_and_adversarial_sections_present(first_report):
    """Ревизия MVP, приоритет 1: OOD и adversarial входят в каждый отчёт."""
    ood = first_report["ood"]
    assert ood["param_shift"]["transfer_gain_pp"] >= 10.0       # переносится
    assert ood["semantic_shift"]["transfer_gain_pp"] <= 0.0     # честный негативный результат
    adv = first_report["adversarial"]
    assert adv["injection_mild_40"]["routed_rate"] == pytest.approx(0.0)
    assert adv["injection_aggressive_70"]["degradation_on_routed_pp"] >= 5.0


def test_cost_full_accounting(first_report):
    """Ревизия MVP, приоритет 1: стоимость с полной формулой и разбивкой."""
    c = first_report["cost"]
    assert "input + output + routing_overhead" in c["formula"]
    b = c["breakdown"]
    assert b["tokens_expert"] > 0 and b["tokens_host"] > 0 and b["tokens_routing"] == 0
    assert "GPU-время" in c["cost_model_note"]


def test_reproducibility_of_quality_metrics(demo_env):
    """Две независимые прогонки дают идентичные метрики качества
    (latency — время исполнения и в сравнение не входит)."""
    r1 = run_benchmark(demo_env["host"], demo_env["package"], build_data(13), seed=13)
    r2 = run_benchmark(demo_env["host"], demo_env["package"], build_data(13), seed=13)
    skip = {"latency_overhead_pct"}
    assert {k: v for k, v in r1["quality"].items() if k not in skip} == \
           {k: v for k, v in r2["quality"].items() if k not in skip}
    assert r1["token_accounting"] == r2["token_accounting"]
    assert r1["cost"] == r2["cost"]
    assert r1["routing_counts"] == r2["routing_counts"]
    assert r1["ood"] == r2["ood"]
    assert r1["adversarial"] == r2["adversarial"]


def test_acceptance_logic():
    good = {"domain_gain_pp": 15.0, "general_degradation_pp": 1.0,
            "general_safety_evidence": "adversarial", "routing_accuracy": 0.9,
            "token_overhead_pct": 2.0, "latency_overhead_pct": 5.0, "fallback_rate_general": 1.0}
    assert all(e["pass"] for e in evaluate_acceptance(good))
    bad = dict(good, domain_gain_pp=5.0, general_degradation_pp=3.0)
    entries = {e["criterion"]: e["pass"] for e in evaluate_acceptance(bad)}
    assert not entries["domain_gain_pp"]
    assert not entries["general_degradation_pp"]
    assert entries["routing_accuracy"]
    # парный критерий (анти-Goodhart): "none" — провал, "routed_subset" — допуск
    no_evidence = dict(good, general_safety_evidence="none")
    entries = {e["criterion"]: e["pass"] for e in evaluate_acceptance(no_evidence)}
    assert not entries["general_safety_evidence"]
    routed = dict(good, general_safety_evidence="routed_subset")
    entries = {e["criterion"]: e["pass"] for e in evaluate_acceptance(routed)}
    assert entries["general_safety_evidence"]
