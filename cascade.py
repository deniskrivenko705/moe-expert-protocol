"""Каскадный режим рантайма: дешёвый хост + эксперт закрывает поток,
низкоуверенные запросы эскалируются сильному (дорогому) хосту.

Источник экономии на реальных моделях — не «эксперт дешевле хоста», а
разница цены токенов в каскаде: большую часть потока обслуживает дешёвая
модель с доменным экспертом, эскалируется только неопределённое, в пределах
явного бюджета (``max_escalation_rate``). Это runtime-режим, а не скрипт
(P1 ревизии, docs/DESIGN_REV2.md).

Триггеры эскалации:
- routed-строка с confidence ниже ``routed_confidence_floor`` — роутер
  выбрал эксперта, но не уверен;
- fallback-строка с малой маржой вероятностей дешёвого хоста
  (``host_margin_floor``) — хост сам «не знает».
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from uea.routing.accounting import AccountingMiddleware


@dataclass
class CascadeConfig:
    routed_confidence_floor: float = 0.85   # эскалация routed-строк ниже этой уверенности
    host_margin_floor: float = 0.30         # эскалация fallback-строк с маржой ниже этой
    max_escalation_rate: float = 0.30       # бюджет эскалации (доля запросов)
    strong_cost_per_token: float = 5.0      # относительная цена токена сильного хоста


@dataclass
class CascadeRuntime:
    """Дешёвый рантайм (хост+эксперт) с эскалацией к сильному хосту.

    ``strong_host`` — любой объект с ``predict_batch(token_lists)``;
    возвращает (предсказания, решения, логиты дешёвой ветки, маска эскалации).
    """

    cheap: object  # ExpertRuntime
    strong_host: object
    config: CascadeConfig = field(default_factory=CascadeConfig)
    escalated_mask_history: list = field(default_factory=list)

    # ------------------------------------------------------------------ #
    def _margins(self, logits: np.ndarray) -> np.ndarray:
        z = logits - logits.max(axis=1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(axis=1, keepdims=True)
        part = np.partition(p, -2, axis=1)
        return part[:, -1] - part[:, -2]

    def escalation_mask(self, token_lists, decisions, cheap_logits) -> np.ndarray:
        """Кого эскалировать: уверенность/маржа ниже порогов + бюджет."""
        n = len(token_lists)
        want = np.zeros(n, dtype=bool)
        margins = self._margins(np.asarray(cheap_logits, dtype=float))
        for i, d in enumerate(decisions):
            if d.routed:
                want[i] = float(d.confidence) < self.config.routed_confidence_floor
            else:
                want[i] = bool(margins[i] < self.config.host_margin_floor)
        rate = float(want.mean()) if n else 0.0
        if rate > self.config.max_escalation_rate and want.any():
            # бюджет эскалации: берём самые неуверенные
            score = np.empty(n, dtype=float)
            for i, d in enumerate(decisions):
                score[i] = (1.0 - float(d.confidence)) if d.routed else (1.0 - margins[i])
            k = max(1, int(self.config.max_escalation_rate * n))
            top = np.argsort(-score)[:k]
            budgeted = np.zeros(n, dtype=bool)
            budgeted[top] = True
            want = want & budgeted
        return want

    def predict_batch(self, token_lists, budget=None):
        """(предсказания, решения, логиты дешёвой ветки, маска эскалации)."""
        preds, decisions, logits = self.cheap.predict_batch(token_lists, budget=budget)
        preds = np.asarray(preds).copy()
        want = self.escalation_mask(token_lists, decisions, logits)
        if want.any():
            strong_preds = self.strong_host.predict_batch([token_lists[i] for i in np.nonzero(want)[0]])
            preds[want] = np.asarray(strong_preds, dtype=preds.dtype)
        self.escalated_mask_history.append(want)
        return preds, decisions, logits, want

    # ------------------------------------------------------------------ #
    def summary(self) -> dict:
        all_mask = (np.concatenate(self.escalated_mask_history)
                    if self.escalated_mask_history else np.zeros(1, dtype=bool))
        n = int(all_mask.size)
        return {
            "requests": n,
            "escalated": int(all_mask.sum()),
            "escalation_rate": round(float(all_mask.mean()), 4) if n else 0.0,
            "max_escalation_rate": self.config.max_escalation_rate,
            "strong_cost_per_token": self.config.strong_cost_per_token,
        }


def run_cascade_evaluation(cheap_host, strong_host, package_dir, data, seed: int = 13,
                           confidence_threshold: float = 0.6, budget: int = 1) -> dict:
    """Сравнение конфигураций на одном потоке: дешёвый хост / хост+эксперт /
    каскад / только сильный хост.

    Стоимость — в токен-эквивалентах дешёвого хоста (токен сильного умножается
    на ``strong_cost_per_token``). Детерминировано при фиксированном seed.
    """
    from uea.routing.runtime import ExpertRuntime

    runtime = ExpertRuntime.from_package(package_dir, cheap_host,
                                         confidence_threshold=confidence_threshold, budget=budget)
    cfg = CascadeConfig()
    cascade = CascadeRuntime(runtime, strong_host, cfg)

    rows = list(data.domain_test) + list(data.general_test)
    labels = np.array([r.intent for r in rows])
    is_domain = np.array([r.is_domain for r in rows])
    tokens = np.array([len(r.tokens) for r in rows], dtype=np.int64)

    # host-only: дешёвый хост без эксперта
    host_only_preds = np.array(cheap_host.predict_batch([r.tokens for r in rows]))

    # single: дешёвый хост + эксперт, через accounting-слой
    mw = AccountingMiddleware(runtime)
    single_preds, _, _ = mw.predict_batch(
        [r.tokens for r in rows], budget=budget, task_prefix="single",
        success_fn=lambda p, i: int(p[i]) == int(labels[i]),
    )

    # cascade: chunks по 128, как в serving-бенчмарке
    cascade_preds = []
    for i in range(0, len(rows), 128):
        p, _, _, _ = cascade.predict_batch([r.tokens for r in rows[i:i + 128]], budget=budget)
        cascade_preds.append(np.asarray(p))
    cascade_preds = np.concatenate(cascade_preds)
    esc_all = np.concatenate(cascade.escalated_mask_history)

    # strong-only: сильный хост на всём потоке (верхняя граница качества/цены)
    strong_preds = np.array(strong_host.predict_batch([r.tokens for r in rows]))

    def _acc(p, mask=None):
        sel = slice(None) if mask is None else mask
        return round(float((np.asarray(p)[sel] == labels[sel]).mean()), 4)

    split_metrics = {}
    for name, mask in (("domain", is_domain), ("general", ~is_domain), ("all", None)):
        split_metrics[name] = {
            "host_only": _acc(host_only_preds, mask),
            "single": _acc(single_preds, mask),
            "cascade": _acc(cascade_preds, mask),
            "strong_only": _acc(strong_preds, mask),
            "escalation_rate": round(float(esc_all[mask].mean()), 4) if mask is not None
            else round(float(esc_all.mean()), 4),
        }

    # стоимость: токен-эквиваленты дешёвого хоста на одну успешную задачу.
    # Сильный хост тарифицируется по своей цене (strong_cost_per_token).
    single_cost = mw.summary()["cost_units_per_successful_task"]
    strong_successes = int((strong_preds == labels).sum())
    strong_cost = round(float(tokens.sum() * cfg.strong_cost_per_token) / max(1, strong_successes), 4)

    cascade_successes = int((cascade_preds == labels).sum())
    weighted_tokens = int((tokens * np.where(esc_all, cfg.strong_cost_per_token, 1.0)).sum())
    cascade_cost = round(weighted_tokens / max(1, cascade_successes), 4)

    return {
        "meta": {
            "seed": seed,
            "runtime_mode": "cascade",
            "strong_cost_per_token": cfg.strong_cost_per_token,
            "routed_confidence_floor": cfg.routed_confidence_floor,
            "host_margin_floor": cfg.host_margin_floor,
            "max_escalation_rate": cfg.max_escalation_rate,
            "n_rows": len(rows),
        },
        "accuracy": split_metrics,
        "escalation": cascade.summary(),
        "cost_per_successful_task": {
            "cheap_single": single_cost,
            "strong_only": strong_cost,
            "cascade": cascade_cost,
            "unit": "токен-эквивалент дешёвого хоста; GPU/KV не учтены (Phase 2)",
        },
        "note": (
            "Каскад: дешёвый хост+эксперт закрывает уверенный поток, неуверенные "
            "запросы эскалируются сильному хосту в пределах бюджета эскалации. "
            "В реальном стеке дешёвый хост — малая MoE, сильный — большой генерал."
        ),
    }
