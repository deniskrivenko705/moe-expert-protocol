# Roadmap: Phase 2 и Phase 3

Приоритизация после ревизии MVP и архитектурной ревизии 2
([docs/DESIGN_REV2.md](DESIGN_REV2.md)): сначала переносимость на реальные
компоненты, затем оптимизации serving-уровня.

## Ревизия 2 — архитектурные правки (выполнено в MVP)

| Приоритет | Правка | Статус / точка входа |
| --- | --- | --- |
| P0 | `compatibility_class: A\|B\|C` + отказ установщика для B/C | **сделано**: `schemas/manifest.schema.json`, `core/installer.py`, `core/validator.py` |
| P0 | Парные критерии R1/R2 (анти-Goodhart): `general_safety` в паспорте, отказ от «пустой метрики» | **сделано**: `schemas/behavioral_passport.schema.json`, `core/installer.py` (SyntheticVerifierBackend считает деградацию только на непустом подмножестве), `bench/acceptance.py` (критерий `general_safety_evidence`) |
| P0 | Token accounting как middleware | **сделано**: `routing/accounting.py`, бенчмарк переведён на слой |
| P1 | Каскад «дешёвый хост+эксперт → эскалация» | **сделано**: `routing/cascade.py`, `uea demo --mode cascade` |
| P1 | Prompt caching + сжатие контекста в рантайм | спроектировано; реализация в serving-стеке (Phase 2, п. 17 ниже) |
| P1 | Verification gate обязателен в установке | **сделано** для классовых требований B/C и general_safety |
| P2 | Cross-family Procrustes на реальных токенизаторах | Phase 2 (класс B) |
| P2 | Per-token mixture — честный top-any вместо top-1 (R3) | Phase 2: `weights` смеси вычисляются, но рантайм применяет top-1 |
| P3 | Свой реестр | **отменён**: реестр = HF Hub + verification gate; локальный `registry/` — только destination установки |

## Phase 2 — Реальные компоненты (приоритет 1 ревизии)

| Задача | Точка входа | Состояние / что нужно |
| --- | --- | --- |
| **Обучаемый SLM-роутер** вместо token-mask (фичи: router scores, token identity, confidence, budget) | `uea/routing/router.py` (режим `cosine` — заготовка) | OOD `semantic_shift` показал: token-mask не детектирует сдвиг. SLM-роутер обучается на телеметрии; budget на его оверхед ≤5–10% (ТЗ §6) закладывается в замер |
| **Реальный LoRA-эксперт на open-weight MoE** (Qwen/DeepSeek) | `docs/REAL_HOST_GUIDE.md`, `uea/adapter/transformers_adapter.py` | нужен GPU-контур; паспорт заполняется реальным верификатором |
| **Token Aligner на реальных токенизаторах** (BPE vs SentencePiece) | `uea/adapter/token_aligner.py` | MVP-выравнивание по форме токена + порог coverage ≥ 0.9 уже в установщике; далее — статистическое выравнивание по параллельным пробам |
| **Procrustes на разных hidden_size** | `procrustes_rectangular` | полуортогональный перенос d_x≠d_y реализован и протестирован; далее — якоря из скрытых состояний реальных хостов |
| **Latency на реальном serving** (vLLM/SGLang) | `BatchRouteDecisions` (массивы без per-row объектов) | модель стоимости в MVP — только токены; GPU/KV не учтены |

## Phase 2 — Cross-family и экономия токенов (ТЗ §5)

| № (ТЗ §5) | Задача | Точка входа в коде | Состояние |
| --- | --- | --- | --- |
| 12 | Token Aligner для несовместимых токенизаторов | `uea/adapter/token_aligner.py` | MVP: поверхностное выравнивание, сериализация, coverage-порог; далее — статистическое выравнивание |
| 13 | Tensor Projector между семействами | `uea/adapter/tensor_projector.py` | MVP: ортогональный и **полуортогональный (cross-dim)** Procrustes; далее — реальные якоря |
| 14 | Per-token routing и защита от интерференции | `router.BatchRouteDecisions` | база готова (score на уровне токена); дальше — активация на подмножестве токенов, hold-out на интерференцию, лимит Kmax |
| 15 | SERE-подобная пере-маршрутизация батчей | `router.route_batch` | пере-маршрутизация низкоуверенных элементов батча к другому эксперту/хосту |
| 16 | AnyExperts-бюджетная активация + virtual experts | `budget`, `weights_of` | top-any уже поддерживает k>1; далее — виртуальные эксперты (смешения пакетов) |
| 17 | Prompt caching и сжатие контекста (LLMLingua) | serving-слой | вне MVP; интеграция в serving-стек хоста |
| 18 | Учёт стоимости: cost per successful task | `token_accounting`, `report.aggregate` | полная формула и разбивка tokens_expert/host/routing уже в отчёте; далее — кэш/сжатие/пере-маршрутизация и GPU-время в расчёте |

## Phase 3 — Глубокая оптимизация и реестр

| № (ТЗ §5) | Задача | Примечание |
| --- | --- | --- |
| 19 | MC#-подобное сжатие: PMQ + OTP | квантование весов эксперта; поле `extensions.quantization` в манифесте |
| 20 | EVICT/AcceptMoE для спекулятивного декодирования | верификация черновиков экспертом |
| 21 | MTP/спекулятивные черновики с бюджетом верификации | совместимо с per-token routing |
| 22 | Реестр экспертов: рейтинг по поведенческой совместимости | расширение `registry/index.json`: паспортные метрики как рейтинг, а не «красота ответов» |
| 23 | CI: воспроизводимость, лицензии, запрет data contamination | CI уже гоняет тесты+воспроизводимость+лицензии; добавить карантин hold-out и проверку источников тестов |
| 24 | Аудит и rollback: неизменяемые ограничения, журнал изменений | audit.jsonl уже пишется; добавить иммутабельность записей и откат по checksum |

## Что уже готово как фундамент

- Формат `moe-expert/1`, схемы, CHECKSUMS — расширение без breaking changes
  через `extensions`.
- Установочный протокол с независимым верификатором — cross-family эксперты
  пойдут тем же контуром (tokenizer-шаг уже знает про `alignments/` и
  отвергает выравнивание с coverage < 0.9).
- Роутер: token-mask — доменный фильтр уровня токена (осознанное ограничение
  MVP, см. README); режим `cosine` и batch-API — база для обучаемого
  SLM-роутера.
- Отчёт бенчмарка с routing_counts / OOD / adversarial — метрики честности
  встроены в CI (сравниваются на воспроизводимость).
- Телеметрия и граф ошибок — контур «изолировать слабые, усиливать сильные».
