"""Быстрый старт через API UEA: сборка demo-эксперта, валидация,
установка и бенчмарк — без CLI, ~5 секунд.

Запуск: python examples/quickstart.py
"""

from __future__ import annotations

from pathlib import Path

from uea.bench.benchmark import run_benchmark
from uea.bench.demo_expert import build_demo_expert_package
from uea.bench.synthetic_host import build_host
from uea.bench.tasks import build_data, build_vocab
from uea.core.installer import SyntheticVerifierBackend, install_package
from uea.core.validator import validate_package

workdir = Path("quickstart_run")
workdir.mkdir(exist_ok=True)

# 1. Детерминированные данные и хост без доменной специализации
data = build_data(seed=13)
host = build_host(data, build_vocab(), seed=101)
host.save(workdir / "host.npz")

# 2. Эксперт: LoRA-дельта (ридж + SVD), routing-тензоры, паспорт, тесты
package = build_demo_expert_package(
    data, host, workdir / "expert", base_checkpoint_hash=host.checkpoint_sha256()
)

# 3. Валидация пакета (схемы, checksums, лицензия, sandbox)
result = validate_package(package)
assert result.ok, result.errors
print(f"Пакет валиден: {package}")

# 4. Установка с независимым верификатором и аудит-логом
install = install_package(
    package, workdir / "registry",
    backend=SyntheticVerifierBackend(host), host=host,
    host_tokenizer_hash=host.tokenizer_hash,
)
assert install.ok, install.to_dict()
print(f"Установлен: {install.expert_id} ({install.decision}), аудит: {install.audit_path}")

# 5. Бенчмарк «хост vs хост + эксперт» и приёмка
report = run_benchmark(host, install.package_path, data, seed=13, out_dir=workdir)
for entry in report["acceptance"]:
    print(f"  [{'PASS' if entry['pass'] else 'FAIL'}] {entry['criterion']}: {entry['actual']} {entry['target']}")
assert report["acceptance_all_pass"]
print(f"Отчёт: {workdir / 'report.json'}; телеметрия: {workdir / 'telemetry.jsonl'}")
