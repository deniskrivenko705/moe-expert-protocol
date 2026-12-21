# План MVP UEA — 4 итерации

Каждая итерация заканчивается работающим артефактом и проверяемым DoD.
Фактическое состояние MVP: все четыре итерации выполнены, см. метрики в
`docs/METRICS.md` и результат прогона в `docs/benchmarks/mvp_report.json`.

## Итерация 1 — Спецификация и упаковка

Объём:
- JSON Schema `manifest`, `behavioral_passport`, `telemetry_event`
  (`uea/schemas/`);
- формат пакета `moe-expert/1` + writer/reader safetensors (официальный с
  фолбэком на встроенный, `uea/packaging/sft.py`);
- exporter `pack_expert()` и загрузчик `load_package()`;
- CHECKSUMS (sha256, полный охват файлов);
- CLI: `make-demo-expert`, `validate`.

DoD: пакет собирается, проходит схему и checksums, читается обратно без
потерь; подмена байта ловится тестами (`tests/test_checksums.py`,
`tests/test_packaging.py`).

## Итерация 2 — Валидация и установка

Объём:
- валидатор пакета: структура, схемы, лицензия, тест-сьюты, веса
  (`uea/core/validator.py`);
- sandbox-политика: запрет кода/симлинков/`..`/превышения размеров
  (`uea/security/sandbox.py`);
- установочный протокол из 6 шагов с аудит-логом и реестром
  (`uea/core/installer.py`);
- поведенческий верификатор (`SyntheticVerifierBackend`), пороги допуска;
- запрет установки без верификатора, provisional-режим с аудитом.

DoD: допуск/отказ работают по правилам; каждый шаг в `audit.jsonl`;
отказы на подделке checksums, плохой лицензии, коде в пакете и низких
метриках покрываются тестами (`tests/test_validator.py`,
`tests/test_installer.py`).

## Итерация 3 — Роутер, адаптер, телеметрия

Объём:
- лёгкий роутер: token-mask + cosine режимы, confidence gating,
  budget-aware top-any, обязательный fallback (`uea/routing/router.py`);
- рантайм эксперта на хосте (`uea/routing/runtime.py`), референсный
  Transformers-адаптер (`uea/adapter/transformers_adapter.py`);
- token accounting (`uea/routing/token_accounting.py`);
- телеметрия: события по схеме, отчёты, граф ошибок (`uea/telemetry/`);
- Token Aligner, Tensor Projector, Slot Mapper (`uea/adapter/`).

DoD: эксперт активируется только по решению роутера; на общих задачах —
fallback; token accounting и телеметрия пишутся; batch-путь роутера без
по-строчных Python-объектов (`tests/test_router.py`, `tests/test_telemetry.py`).

## Итерация 4 — Бенчмарк и приёмка

Объём:
- детерминированный synthetic host и генератор задач (`uea/bench/`);
- сборка demo-эксперта: обучение LoRA-дельты (ридж + SVD), routing-тензоры,
  паспорт, тест-сьюты (`uea/bench/demo_expert.py`);
- бенчмарк «хост без эксперта vs хост + эксперт» с приёмочными критериями
  ТЗ (`uea/bench/benchmark.py`, `uea/bench/acceptance.py`);
- CI: тесты, воспроизводимость (двойной прогон, сравнение метрик без
  latency), проверка лицензий (`.github/workflows/ci.yml`,
  `scripts/check_reproducibility.py`, `scripts/check_licenses.py`).

DoD: `uea demo` воспроизводимо проходит все приёмочные критерии; критерий
«воспроизводимость 100%» проверяется в CI на двух независимых прогонах.
