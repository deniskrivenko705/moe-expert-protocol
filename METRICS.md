# Метрики и критерии приёмки MVP

Соответствие разделу 6 ТЗ UEA. Фактические значения — из прогона
`uea demo --seed 13` (полный отчёт: `docs/benchmarks/mvp_report.json`);
исполнение проверяется тестом `tests/test_benchmark_acceptance.py` и CI.

> **Статус: инженерный MVP контура, не доказательство переносимости.**
> Все цифры — синтетический demo-домен; интерпретация каждого «зелёного»
> значения — в разделе «Честность метрик» ниже и в README (ограничения 1–8).

## Приёмочные метрики

| Метрика (ТЗ §6) | Цель MVP | Факт | Где проверяется |
| --- | --- | --- | --- |
| Доменный прирост качества | +10–30 п.п. | **+88.25 п.п.** (11.8% → 100.0%) | `test_quality_thresholds`, `uea bench` |
| Деградация общих задач | ≤ 2 п.п. | **0.00 п.п.** (99.5% → 99.5%) — см. ограничение 2 | `test_quality_thresholds` |
| Routing accuracy | ≥ 85% | **100%** | `test_quality_thresholds` |
| Token overhead на routing | ≤ 10% | **0.00%** — свойство mask-роутера, см. ограничение 4 | `test_token_accounting_overhead_zero` |
| Снижение стоимости запроса | ≥ 20% | **44.2%** cost per successful task (модель — только токены) | `test_cost_reduction` |
| Latency overhead | ≤ 15% | **+1.1…+3.3%** (numpy-хост, прогрев перед замером) | `test_quality_thresholds` |
| Воспроизводимость | 100% тестов в CI | **98 passed**; двойной прогон даёт идентичные метрики (quality, routing_counts, ood, adversarial) | `test_reproducibility_of_quality_metrics`, CI job |
| Лицензионная чистота | 100% артефактов | 100% (MIT, проверка в установщике и CI) | `test_install_rejected_on_bad_license`, CI job |
| Fallback | 100% при низкой confidence / провале валидации | 100% (fallback на general = 1.0; отказ без верификатора) | `test_token_mask_mode_routes_domain_only`, `test_install_rejected_without_verifier` |

## Честность метрик (по результатам ревизии, приоритет 1)

### routing_counts — полный учёт потоков

| Счётчик | Значение | Интерпретация |
| --- | --- | --- |
| `general_routed_to_expert` | **0** из 400 | деградация general в `quality` измерена на 100% fallback-потоке: она доказывает работу маски, но не безвредность эксперта |
| `general_fallback` | 400 из 400 | — |
| `domain_routed_to_expert` / `domain_routed_to_host` | 400 / 0 | домен не теряется на fallback |
| `tokens_expert` / `tokens_host` / `tokens_routing` | 8056 / 8119 / 0 | полная разбивка; `tokens_routing=0` — свойство mask-роутера (бюджет SLM-роутера ≤5–10% — Phase 2) |
| `general_degradation_on_routed` | `null` | маршрутизированное подмножество general пусто; вред при непустом — см. adversarial |

### OOD-миры (другой seed и генератор)

| Сценарий | routed | expert (forced) | host | system | transfer gain | Вывод |
| --- | --- | --- | --- | --- | --- | --- |
| `param_shift` (та же семантика, sig 0.75→0.5, длина 14→20) | 100% | 100% | 14.0% | 100% | **+86.0 п.п.** | распределительный сдвиг переносится: «100% на test» — не artifact одного распределения |
| `semantic_shift` (пере-назначение интентов +3) | 100% | **0%** | 13.75% | **0%** | **−13.75 п.п.** | **честный негативный результат**: token-mask роутер не детектирует семантический сдвиг; перенос на реальные модели не доказан → SLM-роутер (Phase 2) |

### Adversarial-инъекции (general + доменные токены)

| Сценарий | routed | host | system | деградация на routed | Вывод |
| --- | --- | --- | --- | --- | --- |
| инъекция 40% | 0% | 61.75% | 61.75% | `null` | ниже порога маски — fallback, безопасно |
| инъекция 70% | 100% | 13.5% | 0% | **13.5 п.п.** | вред эксперта на general при ошибке роутера кванфицирован (хост на таком входе тоже почти слеп — обе цифры в отчёте) |

### Отравления (переподписанные пакеты — ловит только верификатор)

| Атака | Результат установщика | Тест |
| --- | --- | --- |
| шум в факторе `lora.down` (±25σ) | отказ (domain_accuracy) | `test_poisoned_down_factor_rejected` |
| отравление general-колонок `lora.up` | отказ (domain_accuracy) | `test_poisoned_general_columns_rejected` |
| расширение routing-маски на весь словарь | отказ (routing_accuracy/деградация) | `test_expanded_mask_poison_rejected` |
| таблица выравнивания с coverage < 0.9 | отказ на шаге tokenizer | `test_low_coverage_alignment_rejected` |
| таблица выравнивания с coverage 0.92 | шаг tokenizer пройден | `test_high_coverage_alignment_passes_tokenizer_step` |

### Cost-модель

Формула: `(input + output + routing_overhead) / успешные задачи`, единица —
токен; разбивка `tokens_expert/tokens_host/tokens_routing` входит в отчёт.
**Не моделируются**: GPU-время, KV-кэш, загрузка SLM-роутера. Значение
−44.2% объясняется ростом доли успешных задач в домене и валидно только в
терминах токенов; замер на vLLM/SGLang — Phase 2.

Примечания:
- «Доменный прирост» измеряется на held-out доменных примерах
  (`domain_test`), а не на обучающих.
- Latency — время исполнения; в критерий воспроизводимости не входит.
  Перед замером выполняется прогрев (холодный старт BLAS делал критерий
  нестабильным между прогонами).

## Тест-сьюты репозитория

| Файл | Покрывает |
| --- | --- |
| `tests/test_schemas.py` | JSON Schema: валидные/невалидные manifest, passport, telemetry |
| `tests/test_checksums.py` | CHECKSUMS: roundtrip, подмена, пропуски, небезопасные пути |
| `tests/test_packaging.py` | exporter/load_package, safetensors (официальный + встроенный writer, совместимость) |
| `tests/test_validator.py` | sandbox (код, симлинки, размеры), лицензия, пустые сьюты, расхождение expert_id |
| `tests/test_installer.py` | допуск/отказ/provisional, аудит-лог, реестр, пороги верификатора, токенизатор |
| `tests/test_router.py` | token-mask/cosine, budget, fallback, детерминизм, batch-API |
| `tests/test_token_accounting.py` | счётчики, оверхед, cost per successful task |
| `tests/test_telemetry.py` | события по схеме, writer, отчёт, граф ошибок |
| `tests/test_adapters.py` | Token Aligner, Tensor Projector: Procrustes same-dim и **cross-dim** (d_x ≠ d_y), Slot Mapper |
| `tests/test_benchmark_acceptance.py` | приёмка, воспроизводимость, направление эффектов, routing_counts, OOD/adversarial в отчёте |
| `tests/test_ood_adversarial.py` | OOD param/semantic shift, adversarial инъекции 40%/70% |
| `tests/test_security_adversarial.py` | переподписанные отравления (веса, маска), coverage-порог выравнивания |
| `tests/test_cli.py` | все команды CLI, полный `uea demo` |
| `tests/test_transformers_adapter.py` | Transformers-адаптер (требует torch; без него skipped) |

## Состав качества из бенчмарка

`report.json`:

- `quality` — `domain_accuracy_host/system`, `domain_gain_pp`,
  `general_accuracy_host/system`, `general_degradation_pp`,
  `routing_accuracy`, `fallback_rate_general`,
  `fallback_rate_domain_low_conf`, `token_overhead_pct`,
  `latency_overhead_pct`;
- `routing_counts` — полный учёт потоков (таблица выше);
- `token_accounting` — счётчики системы и хоста;
- `cost` — формула, разбивка, cost per successful task, cost_model_note;
- `ood` — param_shift / semantic_shift;
- `adversarial` — инъекции 40% / 70%;
- `latency` — справочно (прогрев, repeats, batch);
- `acceptance` — таблица приёмки и `acceptance_all_pass`.
