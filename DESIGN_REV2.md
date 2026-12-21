# Ревизия 2: архитектурные правки (дизайн-запись)

Дата: 2026-12-21. Основа: внешняя архитектурная ревизия MVP (три правки) +
код-ревью R1/R2/R3. Формат пакета, sandbox, аудит, детерминизм и честность
README **не меняются** — они признаны правильными.

## Правка 1. Классы совместимости вместо «универсального эксперта»

Один протокол для `lora | full_moe_expert` создавал ложное обещание
«любой эксперт в любую модель». Реальность — три класса с разной степенью
зрелости:

| Класс | Определение | Зрелость |
| --- | --- | --- |
| **A** | same-family LoRA (одно семейство, тот же токенизатор) | реалистично сегодня; MVP-путь |
| **B** | cross-family LoRA через проекцию (Procrustes) | Phase 2: нужны реальные токенизаторы и разные hidden_size |
| **C** | full MoE expert transfer | исследование, не MVP: полные эксперты не переносятся без проекции — отдельная научная задача |

**Реализация.**
- `manifest.compatibility_class: A|B|C` — обязательное поле
  (`uea/schemas/manifest.schema.json`).
- Гейт установщика (`uea/core/installer.py`, шаг `compatibility_class`):
  класс C — отказ всегда («research, не допускается в MVP»); класс B —
  отказ без `alignments/token_map.json` (coverage ≥ 0.9),
  `passport.extensions.transfer.param_shift_gain_pp ≥ 10` и
  `manifest.provenance.projection_method`. Те же правила в валидаторе —
  `uea validate` отклоняет пакет до установки.
- Манифест дополнен необязательным блоком `provenance`
  (data_sources / projection_method / teacher / license_of_sources) —
  происхождение артефакта обязательно для класса B и для дистиллированных
  экспертов.

Формулировка протокола: «взаимозаменяемость в пределах класса», не
«универсальность».

## Правка 2. Источник экономии — каскад, кэш и бюджетирование, не «эксперт дешевле хоста»

−44.2% на синтетике — свойство toy-хоста. На реальных MoE экономия
приходит из трёх мест; архитектура поддерживает их как first-class режимы
рантайма:

1. **Каскад** (реализован, `uea/routing/cascade.py`, `uea demo --mode cascade`):
   дешёвый хост+эксперт закрывает уверенный поток; эскалация сильному
   хосту — по confidence роутера или марже дешёвого хоста, в пределах
   бюджета `max_escalation_rate`. Замер на синтетике: эскалация 15.4%
   (домен 0% / общие 30.8%), точность 99.8% → 100%, стоимость 21.3 → 32.0
   против 101.1 у «всё на сильном хосте» (токен-эквиваленты, strong=5×).
2. **Prompt caching + сжатие контекста** (LLMLingua/LongLLMLingua) —
   спроектировано как слой оптимизации рантайма (тоски входа в
   `docs/ROADMAP.md`, Phase 2, пункт 17); в MVP не реализовано — требует
   serving-стека.
3. **Бюджетная маршрутизация**: `budget > 1` в MVP — декорация (R3:
   веса смеси считаются, но рантайм применяет top-1). Честная фиксация в
   docstring и ROADMAP; per-token mixture — Phase 2 (P2 ревизии).

## Правка 3. Token accounting и verification gate — ядро, а не отчёт/скрипт

- **AccountingMiddleware** (`uea/routing/accounting.py`): каждый вызов
  `predict_batch` проходит через слой учёта (input/output/routing, потоки
  эксперт/хост/fallback, успех, latency, пер-записи). Бенчмарк переведён
  на middleware — постфактум-подсчёт по массивам убран. Без слоя «экономия
  токенов» недоказуема, а агентная оптимизация схлопывается в Goodhart.
- **Парные критерии безвредности (R1/R2) в схеме паспорта**:
  `passport.general_safety` (`evidence: routed_subset | adversarial | none`,
  `n_general_routed`, `degradation_on_routed_pp`, adversarial-показатели).
  Установщик и валидатор отклоняют «пустую метрику»
  (`degradation_pp` при `n_general_routed = 0`). Верификатор считает
  деградацию только на непустом маршрутизированном подмножестве; при пустом
  — требуется adversarial-свидетельство (mild-инъекция удержана:
  `adversarial_mild_routed_rate ≤ 0.01`).
- **Приёмка**: новый критерий `general_safety_evidence ∈
  {routed_subset, adversarial}` — «none» проваливает приёмку. Пакеты с
  деградацией, измеренной на пустом множестве, больше не проходят
  приёмку и установку.
- OOD/adversarial-тесты, provenance и лицензия — обязательные шаги
  установочного протокола для соответствующих классов (B: alignment +
  transfer + provenance).

## Реестр — Phase 3

Собственный реестр убран из MVP-обязательств: реестр = HF Hub + verification
gate поверх. Локальный `registry/` остаётся только как destination установки
(нужен для аудита и маршрутизации), сетевой реестр и рейтинг — Phase 3.

## Что НЕ менять (зафиксировано)

Формат `moe-expert/1` (manifest + passport + tests + checksums), sandbox и
audit log, детерминизм и воспроизводимость, честность README про
ограничения.

## Приоритеты (статус после этой ревизии)

| Приоритет | Правка | Статус |
| --- | --- | --- |
| P0 | compatibility_class + отказ установщика для B/C | **сделано** |
| P0 | R1/R2 парные критерии в паспорте и установщике | **сделано** |
| P0 | Token accounting как middleware | **сделано** |
| P1 | Каскад как режим рантайма | **сделано** (синтетический замер) |
| P1 | Prompt caching + сжатие контекста в рантайм | спроектировано, Phase 2 (нужен serving) |
| P1 | Verification gate обязателен в установке | **сделано** для классовых требований и general_safety |
| P2 | Cross-family Procrustes на реальных токенизаторах | Phase 2 |
| P2 | Per-token mixture (честный top-any вместо top-1) | Phase 2 |
| P3 | Свой реестр | отменён: HF Hub + gate |

## Изменения схем (moe-expert/1, rev. 2)

- `manifest.schema.json`: `compatibility_class` (required, enum A/B/C),
  `provenance` (optional object).
- `behavioral_passport.schema.json`: `general_safety` (optional, строго
  заданная форма), `suite.n_routed` (optional), `degradation_pp` допускает
  `null` (пустое подмножество).
- Обратная совместимость: пакеты rev.1 без `compatibility_class` больше не
  проходят схему — при переносе добавить поле (класс A для same-family
  LoRA).
