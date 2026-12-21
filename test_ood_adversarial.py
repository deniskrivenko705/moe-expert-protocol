"""OOD-миры и adversarial-инъекции: проверка границ переносимости MVP.

Ревизия MVP, приоритет 1: OOD-тест (другой seed/генератор/семантика) и
кванфикация вреда при обходе роутера. Негативный результат semantic_shift
— осознанный и задокументированный: он обосновывает обучаемый SLM-роутер
в Phase 2.
"""

from __future__ import annotations

import pytest

from uea.bench.ood import run_adversarial_evaluation, run_ood_evaluation
from uea.routing.runtime import ExpertRuntime


@pytest.fixture(scope="module")
def runtime(demo_env):
    return ExpertRuntime.from_package(demo_env["package"], demo_env["host"])


def test_ood_param_shift_transfers(runtime):
    """Тот же словарь и семантика, сдвиг параметров генератора: эксперт
    переносится — «100% на test» не только artifact одного распределения."""
    rep = run_ood_evaluation(runtime.host, runtime, seed=777)
    ps = rep["param_shift"]
    assert ps["routed_rate"] == pytest.approx(1.0)
    assert ps["expert_forced_accuracy"] >= 0.9
    assert ps["transfer_gain_pp"] >= 10.0
    assert ps["ood_general_fallback_rate"] == pytest.approx(1.0)


def test_ood_semantic_shift_does_not_transfer(runtime):
    """Пере-назначение интентов при том же словаре: token-mask роутер не
    детектирует семантический сдвиг, эксперт не переносится. Честный
    негативный результат (ограничение MVP)."""
    rep = run_ood_evaluation(runtime.host, runtime, seed=777)
    ss = rep["semantic_shift"]
    assert ss["routed_rate"] == pytest.approx(1.0)
    assert ss["expert_forced_accuracy"] <= 0.25
    assert ss["system_accuracy"] <= 0.25
    assert ss["transfer_gain_pp"] <= 0.0


def test_adversarial_injection_mild_is_safe(runtime, demo_env):
    """Инъекция 40% доменных токенов: доля маски ниже порога → fallback,
    система ведёт себя как хост (свойство безопасности)."""
    rep = run_adversarial_evaluation(runtime.host, runtime, demo_env["data"], seed=999)
    mild = rep["injection_mild_40"]
    assert mild["routed_rate"] == pytest.approx(0.0)
    assert mild["fallback_rate"] == pytest.approx(1.0)
    assert mild["system_accuracy"] == pytest.approx(mild["host_accuracy"])
    assert mild["degradation_on_routed_pp"] is None


def test_adversarial_injection_aggressive_quantifies_harm(runtime, demo_env):
    """Инъекция 70%: примеры доходят до эксперта — вред на general
    кванфицирован (не «пустое множество»)."""
    rep = run_adversarial_evaluation(runtime.host, runtime, demo_env["data"], seed=999)
    agg = rep["injection_aggressive_70"]
    assert agg["routed_rate"] == pytest.approx(1.0)
    assert agg["degradation_on_routed_pp"] is not None
    assert agg["degradation_on_routed_pp"] >= 5.0
    assert agg["system_accuracy"] < agg["host_accuracy"]
