# UEA — Universal Expert Adapter

Открытая спецификация и референсная реализация **сменных экспертов для
MoE-моделей** (DeepSeek, Qwen, Kimi, GLM, MiniMax и других open-weight).
Не «одна супермодель» и не взлом флагманов, а слой совместимости: эксперт
упаковывается как артефакт `moe-expert/1` с манифестом, поведенческим
паспортом, тестами и лицензией; адаптер приводит его к хосту **в пределах
класса совместимости** (см. «Классы совместимости» ниже); лёгкий роутер
активирует эксперта per-token/per-request с учётом бюджета и обязательным
fallback; каскадный режим эскалирует неуверенные запросы сильному хосту;
token accounting — слой рантайма, а не поле отчёта; телеметрия и граф
ошибок замыкают контур улучшения.

Лицензия: MIT. Только open-weight модели и лицензионно допустимые артефакты.

## Статус: инженерный MVP контура, не доказательство переносимости

> **Что доказано:** пайплайн упаковка → валидация → установка → роутинг →
> бенчмарк работает, приёмочные критерии (включая парный критерий
> безвредности на general) выполнены (109 тестов). **Что НЕ доказано:**
> прирост и переносимость на реальных MoE — все цифры получены на
> детерминированном синтетическом домене. Чтобы считать подход доказанным,
> нужны (см. «Известные ограничения» и [docs/ROADMAP.md](docs/ROADMAP.md)):
> реальный LoRA-эксперт на open-weight MoE, Token Aligner на настоящих
> BPE/SentencePiece и замер latency на vLLM/SGLang.

## Классы совместимости (ревизия 2)

Взаимозаменяемость гарантируется **только внутри класса** — протокол больше
не обещает «любой эксперт в любую модель»:

| Класс | Что это | Статус |
| --- | --- | --- |
| **A** | same-family LoRA: эксперт и хост — одно семейство, тот же токенизатор | допускается в MVP, полный установочный контур |
| **B** | cross-family LoRA через проекцию (Procrustes) | требует `alignments/token_map.json` (coverage ≥ 0.9) + transfer-свидетельство (`passport.extensions.transfer.param_shift_gain_pp ≥ 10`) + `manifest.provenance.projection_method`; иначе установщик отказывает |
| **C** | full MoE expert transfer (перенос полных экспертов DeepSeek ↔ Qwen) | research-класс, **в MVP не допускается** установщиком и валидатором |

`compatibility_class` — обязательное поле манифеста; Origin-пакеты без
provenance (источники данных, метод проекции) для класса B также отклоняются.

Прогон `uea demo --seed 13`:

| Метрика (ТЗ §6) | Цель | Факт |
| --- | --- | --- |
| Доменный прирост | +10–30 п.п. | **+88.25 п.п.** (11.8% → 100.0%) |
| Деградация общих задач | ≤ 2 п.п. | **0.00 п.п.** (см. ограничение 2 ниже) |
| Свидетельство безвредности на general | routed_subset или adversarial | **adversarial** (mild-инъекция удержана: 0% routed) |
| Routing accuracy | ≥ 85% | **100%** |
| Token overhead на routing | ≤ 10% | **0.00%** (свойство mask-роутера, см. ограничение 4) |
| Снижение стоимости запроса | ≥ 20% | **44.2%** (cost per successful task, модель — только токены) |
| Latency overhead | ≤ 15% | **−0.3…+3.3%** (numpy-хост, см. ограничение 6) |
| Воспроизводимость | 100% в CI | двойной прогон — идентичные метрики |
| Лицензии | 100% | MIT, проверка в установщике и CI |
| Fallback | 100% | 1.0 на общих задачах; отказ без верификатора |

Полный отчёт: [docs/benchmarks/mvp_report.json](docs/benchmarks/mvp_report.json).
Подключение реальных хостов: [docs/REAL_HOST_GUIDE.md](docs/REAL_HOST_GUIDE.md).

### Учёт потоков, OOD и adversarial (после ревизии)

В каждый отчёт бенчмарка входят `routing_counts`, `ood` и `adversarial`:

| Показатель | Значение | Интерпретация |
| --- | --- | --- |
| `general_routed_to_expert` | **0** из 400 | деградация general измерена на 100% fallback-потоке — это свойство MVP-роутера, а не доказательство безвредности эксперта |
| `domain_routed_to_host` | 0 из 400 | домен не теряется на fallback |
| `tokens_expert` / `tokens_host` / `tokens_routing` | 8056 / 8119 / 0 | полная разбивка потоков |
| `general_degradation_on_routed` | `null` | пустое маршрутизированное подмножество |
| OOD `param_shift` (другой seed/параметры, та же семантика) | expert 100%, **+86.0 п.п.** | распределительный сдвиг переносится |
| OOD `semantic_shift` (пере-назначение интентов) | expert 0%, **−13.75 п.п.**, routed 100% | **честный негативный результат**: token-mask роутер не детектирует семантический сдвиг → нужен обучаемый SLM-роутер (Phase 2) |
| Adversarial инъекция 40% | fallback 100%, system = host | ниже порога маски — безопасно |
| Adversarial инъекция 70% | routed 100%, деградация **13.5 п.п.** | вред эксперта на general при ошибке роутера кванфицирован |
| Переподписанные отравления (веса/маска) | отказ установщика | ловятся верификатором, а не checksums |

## Учёт и каскад как режимы рантайма (ревизия 2)

Источник экономии на реальных моделях — не «эксперт дешевле хоста», а
**каскад + кэш + бюджетирование**. В MVP реализованы первые два слоя
честного учёта и каскад:

- **AccountingMiddleware** (`uea/routing/accounting.py`) — token accounting
  как слой, через который проходит каждый вызов: input/output/routing,
  потоки эксперт/хост/fallback, успех и latency по каждому запросу.
  «Экономия» без такого слоя недоказуема; постфактум-подсчёт по массивам
  убран из бенчмарка.
- **CascadeRuntime** (`uea/routing/cascade.py`) — дешёвый хост+эксперт
  закрывает уверенный поток, неуверенные запросы эскалируются сильному
  хосту в пределах явного бюджета (`max_escalation_rate`). Триггеры:
  confidence роутера ниже порога или малая маржа дешёвого хоста.

Прогон `uea demo --mode cascade --seed 13` (сильный хост: dim 512, обучен
на немаскированном домене, цена токена 5×):

| Показатель | Значение |
| --- | --- |
| Эскалация | 15.4% потока (бюджет 30%): домен 0%, общие 30.8% |
| Точность (all) | single 99.8% → **cascade 100%** (strong-only 100%) |
| Стоимость успешной задачи | single 21.3 \| **cascade 32.0** \| strong-only 101.1 (токен-экв. дешёвого хоста) |

Каскад дороже single, но в 3.2× дешевле «всё на сильном хосте» — и это
нижняя граница выигрыша: на реальных моделях дешёвый хост ошибается чаще,
поэтому эскалация спасает больше реальных ошибок. Полный отчёт:
`report_cascade.json` в рабочем каталоге демо.

## Известные ограничения MVP (по результатам ревизии)

1. **token-mask роутер — доменный фильтр, не универсальный роутер.** Он
   идеально разделяет домен, потому что сигнал заложен в генератор; в
   реальности эксперт не декларирует маску словаря. OOD `semantic_shift`
   подтверждает: сдвиг не детектируется. Обучаемый SLM-роутер (фичи:
   router scores, token identity, confidence, budget) — Phase 2.
2. **Деградация 0.00 п.п. на general-потоке тривиальна**: general-примеры
   на 100% уходят в fallback. После ревизии 2 это закрыто парным критерием
   (анти-Goodhart): число деградации при `n_general_routed = 0` недействительно —
   паспорт обязан содержать `general_safety` (routed_subset или
   adversarial-свидетельство), установщик и валидатор отклоняют «пустую
   метрику», приёмка требует `general_safety_evidence ≠ none`. Вред
   эксперта на general при обходе роутера кванфицирован (13.5 п.п.).
3. **«Эксперт 100% на test» — свойство одного генератора.** Добавлены
   OOD-тесты: сдвиг параметров переносится (+86 п.п.), семантический сдвиг —
   нет (0%). Перенос на реальные модели не доказан.
4. **Token overhead 0% — свойство mask-роутера.** Бюджет SLM-роутера
   (≤5–10% по ТЗ) не измеряется в MVP; заложен в Phase 2.
5. **Модель стоимости — только токены.** GPU-время, KV-кэш и загрузка
   роутера не учтены; −44.2% нельзя переносить на реальный serving.
6. **Latency на numpy-хосте нерепрезентативна** (батч 128, toy-вычисления).
   Замер на vLLM/SGLang — Phase 2.
7. **Procrustes и Token Aligner проверены синтетически.** Добавлены
   cross-dim тесты (d_x ≠ d_y) и порог coverage ≥ 0.9 в установщике; real
   BPE vs SentencePiece — Phase 2.
8. **Смена дизайна роутера на token-mask — осознанное отклонение**, принятое
   в ходе отладки ради детерминированного fallback; зафиксировано здесь и в
   [specs/PROTOCOL.md](specs/PROTOCOL.md), не выдаётся за универсальное решение.

## Быстрый старт

```bash
pip install -e ".[dev]"
pytest -q                                    # 109 passed
python -m uea.cli demo --workdir demo_run    # полный цикл ~4 секунды
python -m uea.cli demo --workdir demo_run --mode cascade   # + каскад с эскалацией
```

`uea demo` выполняет весь контур: сборка demo-эксперта → валидация пакета →
установка с поведенческим тестом и аудитом → бенчмарк «хост vs хост+эксперт»
→ телеметрия и граф ошибок → приёмка. Код возврата — результат приёмки.

Через API:

```python
from uea.bench.tasks import build_data, build_vocab
from uea.bench.synthetic_host import build_host
from uea.bench.demo_expert import build_demo_expert_package
from uea.bench.benchmark import run_benchmark

data = build_data(13)
host = build_host(data, build_vocab(), seed=101)
build_demo_expert_package(data, host, "expert/", base_checkpoint_hash=host.checkpoint_sha256())
report = run_benchmark(host, "expert/", data, seed=13, out_dir="bench_out")
assert report["acceptance_all_pass"]
```

## CLI

```
uea make-demo-expert --out expert/ --host-npz host.npz [--seed 13]
uea validate        --package expert/
uea install         --package expert/ --registry registry/ [--host-npz host.npz]
                    [--allow-unverified]        # provisional-допуск, аудируется
uea route           --package expert/ --host-npz host.npz --tokens "0 1 2 490"
uea bench           --package expert/ --host-npz host.npz --out bench_out [--json]
uea telemetry       --events bench_out/telemetry.jsonl
uea demo            --workdir demo_run [--seed 13] [--json]
```

## Структура репозитория

```
uea/
  schemas/          JSON Schema: manifest, behavioral_passport, telemetry_event
  core/             checksums, манифест/паспорт, валидатор, установщик + аудит
  packaging/        safetensors (официальный + встроенный), exporter moe-expert/1
  routing/          роутер (token-mask/cosine, budget top-any, fallback), рантайм,
                    token accounting, AccountingMiddleware, CascadeRuntime
  adapter/          Token Aligner, Tensor Projector (Procrustes), Slot Mapper,
                    референсный Transformers-адаптер
  security/         sandbox-политика пакетов
  telemetry/        события по схеме, отчёты, граф ошибок
  bench/            synthetic host, генератор задач, demo-эксперт, бенчмарк,
                    приёмочные критерии, OOD-миры и adversarial-инъекции
  cli.py            make-demo-expert / validate / install / route / bench /
                    telemetry / demo
specs/PROTOCOL.md   спецификация moe-expert/1: формат, установка, безопасность
llms.txt            карта «запрос агента → ответ» для AI-поиска (token efficiency, MoE)
CHANGELOG.md        история версий (Keep a Changelog)
CONTRIBUTING.md     правила разработки и честности
CITATION.cff        цитирование (замените OWNER на свой GitHub-логин)
docs/               план 4 итераций, метрики, roadmap (Phase 2–3), гайд по
                    реальным хостам, результат прогона, дизайн-запись ревизии 2
tests/              109 тестов (pytest): приёмка с парным критерием, воспроизводимость,
                    OOD, adversarial, отравления, классы совместимости, каскад
scripts/            check_reproducibility.py, check_licenses.py (CI)
.github/workflows/  CI: тесты (3.10/3.12) + воспроизводимость + лицензии
```

## Ключевые принципы (из ТЗ)

1. Эксперт — пакет, а не файл: веса + манифест + паспорт + тесты + лицензия + checksums.
2. Совместимость — по поведению: установочный тест решает допуск, «расстояние между базами» — нет.
3. Per-token routing: token-mask сигнал работает на уровне токена (база Phase 2).
4. Budget-aware activation: top-any с softmax-весами не более `budget` экспертов.
5. Fallback обязателен: низкая confidence или провал валидации → работает хост.
6. Телеметрия — не логи, а граф: события → отчёты → граф ошибок.
7. Экономия токенов — near-lossless: cost per successful task вместо tokens/sec.
8. Безопасность: sandbox, запрет произвольного кода, checksums, независимый верификатор; установка без верификатора — только provisional с аудитом.

## Документация

- [Спецификация moe-expert/1](specs/PROTOCOL.md)
- [llms.txt — карта «запрос → ответ» для агентов](llms.txt)
- [Ревизия 2: классы совместимости, каскад, accounting-слой](docs/DESIGN_REV2.md)
- [План MVP на 4 итерации](docs/MVP_PLAN.md)
- [Метрики и критерии приёмки](docs/METRICS.md)
- [Roadmap Phase 2–3](docs/ROADMAP.md)
- [Гайд по реальным хостам](docs/REAL_HOST_GUIDE.md)
- [Отчёт бенчмарка MVP](docs/benchmarks/mvp_report.json)
