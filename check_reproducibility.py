"""Проверка воспроизводимости: два прогона `uea demo --json` дают
идентичные метрики качества, token accounting и стоимость. Latency —
время исполнения и в сравнение не входит.

Использование: python scripts/check_reproducibility.py run1.json run2.json
"""

from __future__ import annotations

import json
import sys

EXCLUDED_QUALITY_KEYS = {"latency_overhead_pct"}


def extract_benchmark(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    # demo --json оборачивает отчёт в ключ "benchmark"; report.json — сам отчёт
    report = data.get("benchmark", data)
    for key in ("quality", "routing_counts", "token_accounting", "cost", "ood",
                "adversarial", "acceptance_all_pass"):
        if key not in report:
            raise SystemExit(f"{path}: нет раздела {key} — это не отчёт бенчмарка")
    return report


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print(__doc__)
        return 2
    r1, r2 = extract_benchmark(argv[1]), extract_benchmark(argv[2])

    q1 = {k: v for k, v in r1["quality"].items() if k not in EXCLUDED_QUALITY_KEYS}
    q2 = {k: v for k, v in r2["quality"].items() if k not in EXCLUDED_QUALITY_KEYS}
    problems = []
    if q1 != q2:
        diff = [k for k in q1 if q1[k] != q2.get(k)]
        problems.append(f"quality расходится: {diff}")
    for key in ("token_accounting", "cost", "routing_counts", "ood", "adversarial"):
        if r1[key] != r2[key]:
            problems.append(f"{key} расходится")
    if not (r1["acceptance_all_pass"] and r2["acceptance_all_pass"]):
        problems.append("приёмка не пройдена хотя бы в одном прогоне")

    if problems:
        print("ВОСПРОИЗВОДИМОСТЬ ПРОВАЛЕНА:")
        for p in problems:
            print(f"  - {p}")
        return 1
    print("Воспроизводимость подтверждена: качество, учёт потоков, cost, OOD и adversarial идентичны.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
