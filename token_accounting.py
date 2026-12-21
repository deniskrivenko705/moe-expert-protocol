"""Token accounting: вход/выход/роутинг-оверхед/активации и стоимость
успешной задачи (cost per successful task), как требует спецификация UEA.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class TokenAccounting:
    """Счётчики токенов по запросам. Единица стоимости — токен."""

    requests: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    routing_overhead_tokens: int = 0
    expert_activation_tokens: int = 0
    fallback_tokens: int = 0
    successes: int = 0

    def add_request(
        self,
        tokens_in: int,
        tokens_out: int = 1,
        routing_overhead: int = 0,
        expert_activated: bool = False,
        success: bool = True,
    ) -> None:
        if tokens_in < 0 or tokens_out < 0 or routing_overhead < 0:
            raise ValueError("счётчики токенов не могут быть отрицательными")
        self.requests += 1
        self.input_tokens += tokens_in
        self.output_tokens += tokens_out
        self.routing_overhead_tokens += routing_overhead
        if expert_activated:
            self.expert_activation_tokens += tokens_in
        else:
            self.fallback_tokens += tokens_in
        if success:
            self.successes += 1

    def summary(self) -> dict:
        total = self.input_tokens + self.output_tokens + self.routing_overhead_tokens
        return {
            "requests": self.requests,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": total,
            "routing_overhead_tokens": self.routing_overhead_tokens,
            "routing_overhead_pct": (
                round(100.0 * self.routing_overhead_tokens / self.input_tokens, 4) if self.input_tokens else 0.0
            ),
            "expert_activation_tokens": self.expert_activation_tokens,
            "expert_activation_share_pct": (
                round(100.0 * self.expert_activation_tokens / max(1, self.input_tokens), 4)
            ),
            "fallback_tokens": self.fallback_tokens,
            # Полный учёт потоков (ревизия MVP, приоритет 1):
            "tokens_expert": self.expert_activation_tokens,
            "tokens_host": self.fallback_tokens,
            "tokens_routing": self.routing_overhead_tokens,
            "successes": self.successes,
            "success_rate": round(self.successes / self.requests, 4) if self.requests else 0.0,
            # cost = (input + output + routing) / успешные задачи; единица — токен.
            # GPU-время, KV-кэш и загрузка SLM-роутера не моделируются (Phase 2).
            "cost_units_per_successful_task": (
                round(total / max(1, self.successes), 4)
            ),
        }
