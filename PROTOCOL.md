# Спецификация moe-expert/1 (UEA)

Открытый формат пакета сменного эксперта для MoE-моделей и протокол его
подключения к хосту. Версия формата: `moe-expert/1`.

## 1. Структура пакета

```
expert/
  manifest.json                 # обязательный: паспорт артефакта
  weights.safetensors           # обязательный: веса (LoRA или full-MoE эксперт)
  behavioral_passport.json      # обязательный: поведенческий паспорт
  tests/
    domain_tests.jsonl          # обязательный: доменные поведенческие тесты
    compatibility_tests.jsonl   # обязательный: тесты совместимости/роутинга
  LICENSE                       # обязательный: текст лицензии
  CHECKSUMS                     # обязательный: sha256 всех файлов пакета
  vocab.json                    # опционально: словарь эксперта (id → форма)
  alignments/token_map.json     # опционально: таблица Token Aligner (Phase 2)
  extensions/                   # опционально: расширения без влияния на совместимость
```

Неизвестные верхнеуровневые элементы допустимы (с предупреждением), но
реестры обязаны их игнорировать. Исполняемые файлы (`.py`, `.so`, `.sh`,
`.exe`, …), симлинки и пути с `..` запрещены (см. раздел 5).

## 2. manifest.json

| Поле | Тип | Описание |
| --- | --- | --- |
| `format` | const | `"moe-expert/1"` |
| `expert_id` | string | `^[a-z0-9][a-z0-9._-]{2,63}$`, уникален в реестре |
| `expert_type` | enum | `lora` \| `full_moe_expert` |
| `base_family` | enum | `qwen` \| `deepseek` \| `kimi` \| `glm` \| `other` |
| `base_checkpoint_hash` | string | `sha256:<hex>` чекпойнта базовой модели |
| `hidden_size` | int | размер скрытого пространства |
| `intermediate_size` | int | размер промежуточного слоя |
| `tokenizer_hash` | string | `sha256:<hex>` токенизатора |
| `routing_schema` | object | `routed_count`, `top_k`, `shared_expert?`, `budget_max?` |
| `slot_mapping` | object | слоты эксперта (например `target_module`, `rank`) |
| `license` | string | каноническое имя лицензии |
| `checksum` | string | `sha256:<hex>` файла `weights.safetensors` |
| `known_failures` | string[] | известные ограничения и провалы |
| `activation_stats` | object | статистика активаций на dev-наборах |
| `extensions` | object | расширения сторонних реализаций |

Схема: `uea/schemas/manifest.schema.json` (JSON Schema draft-07).

## 3. behavioral_passport.json

| Раздел | Поля |
| --- | --- |
| `verifier` | `name`, `version` — кто и чем измерял |
| `suites.domain` | `n_examples`, `dataset_hash`, `metrics{accuracy, …}`, `thresholds` |
| `suites.general` | те же + `metrics.degradation_pp` — деградация общих задач |
| `routing` | `accuracy`, `fallback_rate`, `confidence_threshold`, `budget` |
| `performance` | `latency_overhead_pct`, `token_overhead_pct`, `latency_ms_p50/p95` |
| `limits` | `domains`, `known_failures`, `max_context` |
| `created_at` | ISO-8601 |

Совместимость подтверждается **поведением**, а не «расстоянием между базами»:
метрики паспорта — единственный источник для решения установщика.

## 4. Протокол установки

Шаги выполняются строго по порядку; любой провал — отказ без частичной
установки. Каждый шаг и решение фиксируются в `registry/audit.jsonl`.

1. **checksums** — проверка `CHECKSUMS` (все файлы, полнота покрытия);
2. **sandbox** — политика безопасности (пути, типы файлов, размеры);
3. **schemas_license** — JSON Schema манифеста и паспорта, совпадение
   `expert_id`, лицензия в списке допускаемых;
4. **tokenizer** — `tokenizer_hash` совпадает с хостом (same-family), либо
   присутствует таблица `alignments/token_map.json` (cross-family, Phase 2);
5. **behavioral_test** — независимый верификатор (`VerifierBackend`)
   прогоняет тест-сьюты пакета и возвращает
   `domain_accuracy`, `general_degradation_pp`, `routing_accuracy`;
6. **decision** — допуск (копия в `registry/experts/<id>/`, запись в
   `index.json`) или отказ.

Пороги по умолчанию (`BEHAVIORAL_THRESHOLDS_DEFAULT`, переопределяются
паспортом и вызывающим):

| Порог | Значение |
| --- | --- |
| `domain_min_accuracy` | ≥ 0.80 |
| `general_max_degradation_pp` | ≤ 2.0 |
| `routing_min_accuracy` | ≥ 0.85 |

Установка **без** независимого верификатора запрещена. Явный флаг
`allow_unverified=True` даёт статус `admitted_provisional` и помечается в
аудит-логе как требующий ручной проверки — «нулевая ручная проверка» без
verifier + rollback + audit log недопустима.

## 5. Политика безопасности

- пакет — это **данные**, а не код: произвольный код из пакета не
  запускается никогда;
- запрет: симлинки, абсолютные пути и `..`, исполняемые расширения
  (`.py`, `.so`, `.sh`, `.exe`, …), файлы > 64 MiB (веса — до 8 GiB),
  пакет суммарно > 12 GiB;
- контрольные суммы обязательны для каждого файла; `manifest.checksum`
  дополнительно привязан к весам;
- лицензия проверяется по списку допускаемых (MIT, Apache-2.0, BSD,
  CC-BY-4.0, OpenRAIL-M и т.п.);
- цифровые подписи артефактов — Phase 3 (место в протоколе зарезервировано
  полем `extensions.signature`).

## 6. Маршрутизация и fallback

Router API (спецификация):

```
route(token_batch, host_state, expert_registry, budget)
    -> {expert_ids, weights, fallback, confidence}
```

Реализация `uea.routing.router.LightweightRouter`:

- **token-mask режим** (основной): эксперт декларирует маску доменного
  словаря (`routing.domain_token_mask`); score = доля токенов примера из
  словаря эксперта; работает на уровне отдельного токена;
- **cosine режим**: score = cos(f, c_dom) − cos(f, c_gen) по центроидам
  пакета (нужны признаки хоста);
- вероятность уместности: `p = sigmoid(alpha·(score − threshold))`;
- **confidence gating**: эксперты с `p < confidence_threshold`
  отбрасываются; если ни один не допущен — **fallback на хост** (обязателен);
- **budget-aware top-any**: из допущенных берётся не более `budget`,
  веса смеси — softmax по вероятностям;
- горячий путь возвращает `BatchRouteDecisions` (numpy-массивы), per-row
  объекты строятся лениво.

Порог по умолчанию: `confidence_threshold = 0.6`, `budget = 1` (MVP —
per-request; per-token routing — Phase 2).

**Осознанное ограничение MVP.** token-mask режим — это *доменный фильтр*
по словарю, заявленному экспертом, а не универсальный обучаемый роутер.
Он идеально разделяет домен, чьи токены известны, и не детектирует
семантический сдвиг при том же словаре (см. `ood.semantic_shift` в отчёте
бенчмарка: routed_rate = 1.0, transfer_gain = −13.75 п.п.). Он же не тратит
токены (`tokens_routing = 0`) — в отличие от SLM-роутера, чей оверхед
(≤5–10% по ТЗ §6) должен измеряться отдельно в Phase 2. Отчёт бенчмарка
обязан содержать `routing_counts`, `ood` и `adversarial` — без них
«зелёная» деградация general и cost не интерпретируются.

## 7. Телеметрия

Событие (`uea/schemas/telemetry_event.schema.json`), JSONL:

```json
{
  "task_id": "bench-13-0", "token_id": 0,
  "expert_id": "synthetic-finance-intents-v1",
  "router_score": 0.997, "budget": 1,
  "latency_ms": 0.34, "error": null, "fallback": false,
  "checksum": "sha256:…", "stage": "final",
  "tokens_in": 20, "tokens_out": 1, "success": true,
  "meta": {"is_domain": true, "routing_overhead_tokens": 0}
}
```

Агрегация (`uea.telemetry.report.aggregate`): fallback rate, latency
p50/p95, токены и оверхед, cost per successful task, статистика по
экспертам. Граф ошибок (`ErrorGraph`): узлы — задачи/эксперты, рёбра —
причины (ошибка, fallback); замыкает контур улучшения.

## 8. Adapter API

```
align_tokens(source_tokenizer, target_tokenizer)   # uea.adapter.token_aligner
project_weights(expert, target_slot)               # uea.adapter.tensor_projector
activate(expert_id, token_ids)                     # runtime / transformers_adapter
deactivate(expert_id)                              # set_active(False)
validate(expert_id, test_suite)                    # uea.core.installer
```

## 9. Уровни допуска артефактов

| Статус | Условие |
| --- | --- |
| `admitted` | все шаги пройдены, поведенческий тест сдан |
| `admitted_provisional` | `allow_unverified=True` — требует ручного аудита |
| `rejected` | любой провал; причины в audit log |
