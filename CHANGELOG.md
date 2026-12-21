# Changelog

Формат: [Keep a Changelog](https://keepachangelog.com/ru/1.1.0/), версионирование — SemVer.

## [0.1.0] — 2026-12-21

Первый публичный инженерный MVP полного контура: пакет → валидация →
установка → роутинг → бенчмарк → телеметрия.

### Добавлено
- Формат пакета `moe-expert/1`: манифест + поведенческий паспорт + тесты +
  контрольные суммы, JSON-Schema-валидация (`uea/schemas/`).
- Установочный протокол: checksums → sandbox-политика (без исполняемого кода)
  → схема/лицензия → гейт класса совместимости → выравнивание токенизаторов
  (coverage ≥ 0.9) → поведенческий тест независимым верификатором; audit log.
- Классы совместимости **A/B/C**: A — same-family LoRA (допускается), B —
  cross-family через проекцию (гейт: alignment + transfer-свидетельство +
  provenance), C — full MoE expert transfer (research, отклоняется в MVP).
- Анти-Goodhart парные критерии: `passport.general_safety`, отказ от
  «пустой метрики» (деградация при `n_general_routed = 0`), приёмочный
  критерий `general_safety_evidence`.
- Роутинг: token-mask роутер (cosine — заготовка), confidence-гейт,
  budget top-any (рантайм применяет top-1), обязательный fallback.
- Каскадный режим рантайма с явным бюджетом эскалации
  (`uea/routing/cascade.py`, `uea demo --mode cascade`).
- AccountingMiddleware: token accounting как слой рантайма
  (`uea/routing/accounting.py`); cost per successful task.
- Бенчмарк: синтетический хост, OOD-миры (param/semantic shift),
  adversarial-инъекции, детерминированная воспроизводимость двойным прогоном.
- 109 тестов (pytest), CI (Python 3.10/3.12) с проверками воспроизводимости
  и лицензий; `llms.txt` для агентного поиска.

### Известные ограничения
- Все цифры получены на детерминированном синтетическом домене; переносимость
  на реальные MoE не доказана (Phase 2).
- Token-mask роутер не детектирует semantic shift (−13.75 п.п.) —
  опубликованное честное ограничение, мотивирует обучаемый SLM-роутер.
- Prompt caching/сжатие контекста — спроектировано, реализация в serving-стеке
  (Phase 2). Собственный сетевой реестр отменён: реестр = HF Hub + verification
  gate (Phase 3).
