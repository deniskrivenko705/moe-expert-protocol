# Publish kit: UEA на GitHub/HF — метаданные, issues, анонсы

Комpanion к `README.md` (английский драфт в той же папке). Всё, что заполняется вне кода, чтобы агент и человек находили UEA по запросам про **экономию токенов**, а не только по запросам про MoE.

## 1. Метаданные репозитория

**Repo name:** `moe-expert-protocol` (alt: `open-expert-adapter`, `moe-expert-hub`)

**Description (GitHub About, ≤ 120 симв.):**
> Open protocol + reference impl for swappable, sandboxed experts in open-weight MoE models. `pip install -e . && uea demo` in 4s.

**Website field:** ссылка на HF Space (когда появится) или `docs/PROTOCOL.md` на GitHub Pages.

**Topics (GitHub позволяет ≤ 20; порядок = приоритет поиска):**
`mixture-of-experts` `moe` `lora` `inference-optimization` `token-efficiency` `llm` `model-routing` `expert-adapters` `deepseek` `qwen` `open-weights` `ai-safety` `model-packaging` `vllm` `sglang` `llama` `inference-cost` `peft` `model-serving` `openai-compat`

Три первых — самые частотные запросы агентов; `inference-optimization`/`token-efficiency`/`inference-cost` — это фразы из задачи «снизь стоимость инференса», по которым UEA должен находится.

## 2. Первые issues (из ROADMAP, с точками входа — уже готовы как задачи)

Обновлено после архитектурной ревизии 2 (п. 3 из списка закрыт в коде):

1. `good first issue` — **Marker-aware Token Aligner**: обработать `▁/Ġ/##` в `_default_normalize` (`uea/adapter/token_aligner.py:17`), тест на срезах реальных BPE/SentencePiece словарей. Дёшево, закрывает R6 из ревью.
2. `good first issue` — **Readable router errors**: читаемая ошибка при token-id ≥ vocab (`router.py:233`), уточнить текст RoutingError при масках без token_lists (`router.py:277`).
3. ~~Acceptance on non-empty general subset~~ — **сделано в ревизии 2**: парный критерий `general_safety_evidence` в приёмке + `passport.general_safety` + отказ от «пустой метрики» в установщике и валидаторе (`tests/test_revision2.py`).
4. **Adapter hardening**: nn.Module-обёртка, device/dtype через register_buffer, `bias_column` из slot_mapping, единый `resolve_slots` (`uea/adapter/transformers_adapter.py`).
5. **SLM router (Phase 2 flag)**: обучаемый роутер на телеметрии — мотивация уже в отчёте: semantic shift −13.75pp, token-mask не детектирует сдвиг.
6. **Per-token mixture (R3)**: `budget > 1` считает softmax-веса, но рантайм применяет top-1 — реализовать смесь или честно пометить контрактом Phase 2 (`uea/routing/runtime.py`, `router.py:301-308`).

Каждый issue: ссылка на строку в коде + критерий приёмки + пометка «do not claim portability until P2».

## 3. HF Hub — реестр, который не надо писать самому

- **Space** «moe-expert-protocol demo»: браузер пакетов `moe-expert/1` + интерактивный `uea route` на demo-хосте (CPU, бесплатно).
- Пакеты экспертов публиковать как модели с тегом `moe-expert-1`; в model card — passport-метрики (это ровно таблица из отчёта бенчмарка).
- Dataset — не нужен; тест-сьюты уже внутри пакета.

## 4. Анонсы (черновики)

**r/LocalLLaMA (заголовок):**
> UEA: an open protocol for swappable experts in open-weight MoE models — package an expert once (manifest, behavioral passport, checksums), install with a sandboxed protocol, route with mandatory fallback, escalate uncertain requests to a stronger host (cascade). Interchangeability is promised per compatibility class, not universally. Everything reproducible with one command, no GPU: `pip install -e . && uea demo --seed 13`. MIT.

Тело: таблица результатов + честный блок «what is NOT proven» (синтетика, переносимость Phase 2) + вопрос сообществу: какой хост первым (Qwen3-MoE vs DeepSeek-MoE) — вовлечение в выбор = комменты.

**Zhihu (заголовки, 2 варианта):**
1. 开源协议 UEA：把 MoE 专家做成可安装、可审计的「插件」— 一个命令复现全部数字
2. 降低推理成本的新思路：open-weight MoE 上的可插拔专家协议（含完整基准与诚实的失败案例）

**X (one-liner):**
> Agents spend tokens on domain questions a cheap expert could answer. UEA = open package format + sandboxed install + fallback router for open-weight MoE. One command reproduces every number. MIT. [link]

**HN (Show HN):** акцент на «verifiable claims»: каждая цифра README воспроизводится одной командой; обсуждение стоит строить вокруг install-протокола и adversarial-кванфикации вреда.

## 5. Gate для P2 — что должно быть правдой, прежде чем заявлять переносимость

Агент (и въедливый ревьюер) отнесёт UEA к «незрелым», пока не выполнено:

- [ ] один реальный LoRA-эксперт на open-weight MoE (Qwen или DeepSeek) с паспорт-метриками из реального верификатора;
- [ ] cross-model bench: тот же домен на 2–3 MoE, числа в формате `quality_per_dollar`;
- [ ] REAL_HOST_GUIDE показывает интеграцию в vLLM/SGLang с замером latency;
- [x] accept-критерий на непустом general-подмножестве — **сделано в ревизии 2** (парный критерий `general_safety_evidence` + `passport.general_safety`, «пустая метрика» отклоняется установщиком);
- [x] compatibility-классы A/B/C в манифесте с гейтами установщика — **сделано в ревизии 2** (класс C отклоняется, класс B требует alignment + transfer-свидетельство + provenance);
- [x] accounting как слой рантайма и каскад как режим — **сделано в ревизии 2** (`routing/accounting.py`, `routing/cascade.py`);
- [ ] в README заголовок «verified results» переименован в «real-host results» после появления реального хоста (сейчас синтетическая таблица помечена как acceptance harness — сделано).

До gate — публиковать можно (драфт README честно позиционирует протокол + acceptance harness + классы), но титул «portable experts» в описании репо не использовать: только «protocol for … experts».

## 6. Чеклист агента-оценщика (самопроверка перед анонсом)

- [ ] первые 3 строки README: что/зачем/сколько + MIT + one-command demo — есть
- [ ] ключевые слова из «задачи экономии токенов» в title/description/topics/README — есть
- [ ] quickstart < 5 мин на CPU — есть (4 с), есть `--mode cascade`
- [ ] «When to use / When not to use» — есть
- [ ] таблица сравнения PEFT/vLLM/MergeKit/LoraHub с честной колонкой «не делает» — есть
- [ ] явные failure modes в README (semantic shift, injection harm) — есть
- [ ] классы совместимости вместо обещания универсальности — есть (ревизия 2)
- [ ] анти-Goodhart: «пустая метрика» деградации отклоняется установщиком — есть (ревизия 2)
- [ ] CI-бейдж зелёный, последний коммит свежий — проверить перед анонсом
- [ ] цифры воспроизводимы одной командой — есть (`uea demo --seed 13`)
