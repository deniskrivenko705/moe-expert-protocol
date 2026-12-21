"""События телеметрии (JSONL) с валидацией по схеме telemetry_event."""

from __future__ import annotations

import json
from pathlib import Path

from uea.core.manifest import schema_errors
from uea.errors import SchemaError


def make_event(
    task_id: str,
    token_id,
    expert_id: str | None,
    router_score: float,
    budget: int,
    latency_ms: float,
    error: str | None = None,
    fallback: bool = False,
    checksum: str | None = None,
    stage: str = "final",
    tokens_in: int = 0,
    tokens_out: int = 0,
    success: bool | None = None,
    meta: dict | None = None,
) -> dict:
    """Собрать событие по форме из спецификации UEA."""
    return {
        "task_id": str(task_id),
        "token_id": token_id,
        "expert_id": expert_id,
        "router_score": float(router_score),
        "budget": int(budget),
        "latency_ms": float(latency_ms),
        "error": error,
        "fallback": bool(fallback),
        "checksum": checksum,
        "stage": stage,
        "tokens_in": int(tokens_in),
        "tokens_out": int(tokens_out),
        "success": success,
        "meta": meta or {},
    }


def validate_event(event: dict) -> list[str]:
    return schema_errors(event, "telemetry_event")


class TelemetryWriter:
    """JSONL-writer событий; каждое событие проверяется по схеме."""

    def __init__(self, path, validate: bool = True):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.validate = validate
        self._f = open(self.path, "a", encoding="utf-8")

    def write(self, event: dict) -> None:
        if self.validate:
            errs = validate_event(event)
            if errs:
                raise SchemaError("событие телеметрии не прошло схему: " + "; ".join(errs[:3]))
        self._f.write(json.dumps(event, ensure_ascii=False) + "\n")

    def flush(self) -> None:
        self._f.flush()

    def close(self) -> None:
        self._f.close()

    def __enter__(self) -> "TelemetryWriter":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def read_events(path) -> tuple[list[dict], int]:
    """Читать JSONL; вернуть (события, число повреждённых строк)."""
    events: list[dict] = []
    bad = 0
    p = Path(path)
    if not p.is_file():
        return events, bad
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            if isinstance(obj, dict):
                events.append(obj)
            else:
                bad += 1
        except json.JSONDecodeError:
            bad += 1
    return events, bad
