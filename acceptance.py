"""Критерии приёмки MVP (раздел 6 ТЗ UEA)."""

from __future__ import annotations

# (ключ качества, оператор, целевое значение)
# general_safety_evidence — парный критерий (анти-Goodhart, R1/R2): безвредность
# на general опирается на непустое маршрутизированное подмножество
# (routed_subset) или adversarial-пробу (adversarial); "none" — провал.
CRITERIA = (
    ("domain_gain_pp", "min", 10.0),
    ("general_degradation_pp", "max", 2.0),
    ("general_safety_evidence", "in", ("routed_subset", "adversarial")),
    ("routing_accuracy", "min", 0.85),
    ("token_overhead_pct", "max", 10.0),
    ("latency_overhead_pct", "max", 15.0),
    ("fallback_rate_general", "min", 0.999),
)

DESCRIPTIONS = {
    "domain_gain_pp": "Доменный прирост качества, п.п.",
    "general_degradation_pp": "Деградация общих задач, п.п.",
    "general_safety_evidence": "Свидетельство безвредности на general (routed_subset/adversarial)",
    "routing_accuracy": "Точность роутинга на размеченном наборе",
    "token_overhead_pct": "Токен-оверхед маршрутизации, %",
    "latency_overhead_pct": "Latency-оверхед, %",
    "fallback_rate_general": "Доля fallback на общих задачах",
}


def evaluate_acceptance(quality: dict) -> list[dict]:
    """Проверить качество из бенчмарка против приёмочных порогов MVP."""
    entries = []
    for key, op, target in CRITERIA:
        actual = quality.get(key)
        if actual is None:
            ok = False
        elif op == "min":
            ok = actual >= target
        elif op == "in":
            ok = actual in target
        else:
            ok = actual <= target
        entries.append({
            "criterion": key,
            "description": DESCRIPTIONS[key],
            "target": (">= " + str(target) if op == "min"
                       else "in " + str(target) if op == "in"
                       else "<= " + str(target)),
            "actual": actual,
            "pass": bool(ok),
        })
    return entries


def all_pass(entries: list[dict]) -> bool:
    return all(e["pass"] for e in entries)
