# Подключение UEA к реальным Transformers-хостам

MVP-бенчмарк работает на синтетическом хосте (numpy, детерминирован, без
загрузок). Для реальных моделей (Qwen, DeepSeek, GLM, Kimi — open-weight)
используется референсный адаптер `uea/adapter/transformers_adapter.py`.

## 1. Требования

```bash
pip install -e ".[safetensors]"
pip install torch transformers accelerate   # GPU-сборка torch по документации pytorch.org
```

В песочнице без GPU эти пакеты не устанавливаются — адаптер импортируется
безопасно и тестируется отдельным тестом (autosekип без torch).

## 2. Обучение LoRA-эксперта

Стандартный пайплайн PEFT/Transformers на вашем доменном корпусе:

```python
from peft import LoraConfig, get_peft_model

lora_cfg = LoraConfig(
    r=8, lora_alpha=16,
    target_modules=["model.layers.*.mlp.gate_proj", "model.layers.*.mlp.up_proj"],
    task_type="CAUSAL_LM",
)
model = get_peft_model(base_model, lora_cfg)
# ... обучение на доменных данных ...
```

Ключевое правило: обучать на тех же данных, которые попадут в
`tests/domain_tests.jsonl` — **нельзя** (data contamination). Hold-out
строго вне обучающего корпуса; в CI это проверяется отдельной задачей
(Phase 3).

## 3. Упаковка в moe-expert/1

```python
import numpy as np
from uea.packaging.exporter import pack_expert
from uea.core.manifest import load_schema

tensors = {
    "lora.down": np.asarray(peft_A, dtype=np.float32),   # (rank, hidden)
    "lora.up":   np.asarray(peft_B, dtype=np.float32),   # (hidden_out, rank)
    "lora.scaling": np.array([lora_alpha / r]),
    "routing.centroid_domain": centroid_domain,          # (hidden,) средний hidden state домена
    "routing.centroid_general": centroid_general,        # (hidden,) средний на общих данных
    "routing.alpha": np.array([12.0]),
    "routing.threshold": np.array([0.5]),
}

manifest = {
    "format": "moe-expert/1",
    "expert_id": "finance-ru-intents-v1",
    "expert_type": "lora",
    "base_family": "qwen",
    "base_checkpoint_hash": "sha256:<хеш чекпойнта>",
    "hidden_size": base_model.config.hidden_size,
    "intermediate_size": base_model.config.intermediate_size,
    "tokenizer_hash": "sha256:<хеш токенизатора>",
    "routing_schema": {"routed_count": 1, "shared_expert": False, "top_k": 1, "budget_max": 1},
    "slot_mapping": {"target_modules": ["model.layers.*.mlp.gate_proj"], "rank": 8},
    "license": "Apache-2.0",
    "checksum": "",  # заполнит pack_expert
    "known_failures": ["…"],
    "activation_stats": {},
}

pack_expert(
    "expert/", manifest, passport_dict, tensors,
    domain_tests, compatibility_tests,
    license_text=open("LICENSE").read(),
)
```

Веса конвертируются из PEFT-адаптера: `peft_A`/`peft_B` — матрицы
`base_model.model.layers[i].mlp.gate_proj.lora_A.weight` и `.lora_B.weight`.

## 4. Установка и подключение

```python
from uea.core.validator import validate_package
from uea.core.installer import install_package, VerifierBackend
from uea.adapter.transformers_adapter import TransformersExpertAdapter
from uea.telemetry.events import TelemetryWriter

result = validate_package("expert/")
assert result.ok, result.errors

# VerifierBackend: прогон behavioral-тестов на реальном хосте
# (доменная точность / деградация general / routing accuracy на hold-out)
report = install_package("expert/", "registry/", backend=MyRealHostBackend(model, tokenizer),
                         host_tokenizer_hash=tokenizer_hash)
assert report.ok

with TelemetryWriter("logs/telemetry.jsonl") as writer:
    adapter = TransformersExpertAdapter(model, tokenizer, report.package_path,
                                        telemetry_writer=writer)
    outputs = adapter.generate(prompts, max_new_tokens=256)
```

Адаптер:
- оборачивает модули по `slot_mapping.target_modules` (fnmatch по именам);
- per-request роутинг по среднему hidden state + token-mask;
- при низкой уверенности — fallback на хост (эксперт деактивируется);
- пишет события телеметрии и token accounting.

## 5. vLLM / SGLang

Serving-интеграция (без wrapper'ов на Python-объекты) — Phase 2:
маршрутизация батчей на стороне движка (SERE-подобная пере-маршрутизация),
LoRA-адаптеры через нативный механизм движка, budget-aware активация.
Точка расширения — `BatchRouteDecisions`: решения приходят движку массивом,
per-row объекты строятся только для телеметрии.

## 6. Чек-лист перед выкладкой эксперта в реестр

1. `uea validate --package expert/` — зелёный;
2. hold-out домен/общие не пересекаются с обучением;
3. паспорт заполнен реальным верификатором (имя и версия в `verifier`);
4. лицензия base-модели разрешает производные веса (Qwen Apache-2.0,
   DeepSeek MIT и т.д.);
5. `known_failures` заполнен честно;
6. пересечение `tokenizer_hash` с хостом либо таблица `alignments/`.
