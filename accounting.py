"""AccountingMiddleware: token accounting как слой рантайма, а не поле отчёта.

Каждый вызов ``predict_batch`` проходит через middleware: считаются input/
output/routing-токены, поток эксперт/хост/fallback, успех и latency по
каждому запросу. «Экономия токенов» без такого слоя недоказуема — любой
отчёт можно собрать постфактум, но он не совпадёт с реальным трафиком.

Единица стоимости — токен; GPU-время, KV-кэш и цена загрузки SLM-роутера
не моделируются (Phase 2, см. docs/DESIGN_REV2.md).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from uea.routing.token_accounting import TokenAccounting


@dataclass
class RequestRecord:
    """Пер-запись одного вызова: сырьё для телеметрии и споров о счёте."""

    task_id: str
    tokens_in: int
    routed: bool
    escalated: bool = False
    latency_ms: float = 0.0
    success: bool | None = None
    expert_id: str | None = None


@dataclass
class AccountingMiddleware:
    """Обёртка рантайма: каждый вызов проходит через учёт.

    Использование::

        mw = AccountingMiddleware(runtime, success_fn=lambda p, i: p[i] == labels[i])
        preds, decisions, logits = mw.predict_batch(token_lists)
        mw.accounting.summary()   # cost per successful task и потоки

    ``strong_cost_per_token`` — относительная цена токена этой ветки
    (для каскада: дешёвый хост 1.0, сильный 5.0); итог считается в
    ``weighted_cost_per_successful_task``.
    """

    runtime: object
    accounting: TokenAccounting = field(default_factory=TokenAccounting)
    strong_cost_per_token: float = 1.0
    success_fn: object = None  # Callable[[np.ndarray, int], bool] | None
    records: list[RequestRecord] = field(default_factory=list)
    _counter: int = 0

    def predict_batch(self, token_lists, budget=None, task_prefix: str = "req", success_fn=None):
        """Прогнать батч через рантайм с учётом каждого запроса.

        ``success_fn(preds, i) -> bool`` — атрибуция успеха (например,
        сравнение с эталоном); по умолчанию используется ``self.success_fn``,
        иначе успех считается неизвестным и трактуется как True.
        """
        fn = success_fn if success_fn is not None else self.success_fn
        t0 = time.perf_counter()
        preds, decisions, logits = self.runtime.predict_batch(token_lists, budget=budget)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        for i, toks in enumerate(token_lists):
            d = decisions[i]
            ok = bool(fn(preds, i)) if fn is not None else None
            self.accounting.add_request(
                len(toks), 1, 0, bool(d.routed), bool(ok) if ok is not None else True
            )
            self._counter += 1
            self.records.append(RequestRecord(
                task_id=f"{task_prefix}-{self._counter}",
                tokens_in=len(toks),
                routed=bool(d.routed),
                latency_ms=round(dt_ms / max(1, len(token_lists)), 4),
                success=ok,
                expert_id=d.expert_id if d.routed else None,
            ))
        return preds, decisions, logits

    def route_batch(self, token_lists=None, features=None, budget=None):
        return self.runtime.route_batch(token_lists, features=features, budget=budget)

    @property
    def requests(self) -> int:
        return self.accounting.requests

    def summary(self) -> dict:
        """Счётчики + стоимость с учётом относительной цены токена."""
        s = self.accounting.summary()
        weighted_total = (
            self.accounting.input_tokens
            + self.accounting.output_tokens
            + self.accounting.routing_overhead_tokens
        ) * self.strong_cost_per_token
        s["strong_cost_per_token"] = self.strong_cost_per_token
        s["weighted_cost_per_successful_task"] = round(
            weighted_total / max(1, self.accounting.successes), 4
        )
        return s
