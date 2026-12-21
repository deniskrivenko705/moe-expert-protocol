"""Установочный протокол эксперта: checksums → sandbox → схемы/лицензия →
токенизатор → поведенческий тест → допуск/отказ, аудит и реестр.

Политика: установка без независимого верификатора по умолчанию запрещена
(принцип «никакой нулевой ручной проверки»); допускается только явный
``allow_unverified=True`` с записью provisional-статуса в аудит-лог.
"""

from __future__ import annotations

import json
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path

from uea.core import checksums as checksums_mod
from uea.core.manifest import (
    license_allowed,
    load_manifest,
    load_passport,
    normalize_license,
    schema_errors,
)
from uea.security.sandbox import check_package

BEHAVIORAL_THRESHOLDS_DEFAULT = {
    "domain_min_accuracy": 0.80,
    "general_max_degradation_pp": 2.0,
    "routing_min_accuracy": 0.85,
}

# Минимальное покрытие таблицы выравнивания токенизаторов (cross-family):
# ниже порога установка запрещена (ревизия MVP: aligner без метрики
# покрытия не имеет права пропускать пакет).
ALIGNMENT_MIN_COVERAGE = 0.9

# Классы совместимости (docs/DESIGN_REV2.md): взаимозаменяемость
# гарантируется только внутри класса A | B | C.
CLASS_B_MIN_TRANSFER_GAIN_PP = 10.0

# Adversarial-свидетельство: под mild-инъекцией (доля доменных токенов ниже
# порога) роутер обязан удерживать fallback — иначе «безвредность на general»
# не считается доказанной.
GENERAL_SAFETY_MILD_MAX_ROUTED_RATE = 0.01


@dataclass
class InstallStep:
    name: str
    status: str  # pass | fail | skip
    detail: str = ""

    def to_dict(self) -> dict:
        return {"step": self.name, "status": self.status, "detail": self.detail}


@dataclass
class InstallReport:
    expert_id: str
    decision: str  # admitted | admitted_provisional | rejected
    steps: list[InstallStep] = field(default_factory=list)
    package_path: str = ""
    audit_path: str = ""
    metrics: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.decision in ("admitted", "admitted_provisional")

    def to_dict(self) -> dict:
        return {
            "expert_id": self.expert_id,
            "decision": self.decision,
            "steps": [s.to_dict() for s in self.steps],
            "package_path": self.package_path,
            "audit_path": self.audit_path,
            "metrics": self.metrics,
        }


class VerifierBackend:
    """Интерфейс независимого верификатора поведенческого паспорта."""

    def evaluate(self, package_dir: Path, host=None) -> dict:  # pragma: no cover
        raise NotImplementedError


class SyntheticVerifierBackend(VerifierBackend):
    """Верификатор для demo-хоста: считает метрики по тест-сьютам пакета."""

    def __init__(self, host):
        self.host = host

    def evaluate(self, package_dir: Path, host=None) -> dict:
        from uea.routing.runtime import ExpertRuntime

        runtime = ExpertRuntime.from_package(package_dir, self.host)
        rows, _ = _read_jsonl(Path(package_dir) / "tests" / "domain_tests.jsonl")
        domain_correct = 0
        for row in rows:
            preds, decisions, _ = runtime.predict_batch([row["tokens"]])
            domain_correct += int(preds[0] == row["expected_intent"])
        domain_accuracy = domain_correct / max(1, len(rows))

        compat, _ = _read_jsonl(Path(package_dir) / "tests" / "compatibility_tests.jsonl")
        route_ok = 0
        host_correct = sys_correct = 0
        n_general = 0
        n_general_routed = 0
        for row in compat:
            expect = row.get("expect", {})
            preds, decisions, _ = runtime.predict_batch([row["tokens"]])
            host_pred, = self.host.predict_batch([row["tokens"]])
            behavior = expect.get("behavior")
            routed = bool(decisions[0].routed)
            route_ok += int((behavior == "expert") == routed)
            if behavior == "host":
                n_general += 1
                # Парный критерий (анти-Goodhart): деградация имеет силу
                # только на непустом маршрутизированном подмножестве.
                if routed:
                    n_general_routed += 1
                    host_correct += int(host_pred == expect.get("intent"))
                    sys_correct += int(preds[0] == expect.get("intent"))
        routing_accuracy = route_ok / max(1, len(compat))
        if n_general_routed:
            host_acc = host_correct / n_general_routed
            sys_acc = sys_correct / n_general_routed
            degradation_pp: float | None = max(0.0, (host_acc - sys_acc) * 100.0)
        else:
            degradation_pp = None
        return {
            "domain_accuracy": domain_accuracy,
            "general_degradation_pp": degradation_pp,
            "general_rows_evaluated": n_general,
            "general_rows_routed": n_general_routed,
            "routing_accuracy": routing_accuracy,
            "details": {"domain_rows": len(rows), "compat_rows": len(compat)},
        }


def _read_jsonl(path: Path) -> tuple[list[dict], list[str]]:
    rows, errs = [], []
    if not path.is_file():
        return rows, [f"{path} отсутствует"]
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as e:
            errs.append(str(e))
    return rows, errs


def install_package(
    package_dir,
    registry_dir,
    backend: VerifierBackend | None = None,
    host=None,
    thresholds: dict | None = None,
    host_tokenizer_hash: str | None = None,
    allow_unverified: bool = False,
    license_allowlist=None,
) -> InstallReport:
    """Выполнить установочный протокол и (при допуске) поместить пакет в реестр."""
    package_dir = Path(package_dir)
    registry_dir = Path(registry_dir)
    steps: list[InstallStep] = []
    metrics: dict = {}

    manifest = None
    expert_id = "<unknown>"

    def reject(detail: str) -> InstallReport:
        steps.append(InstallStep("decision", "fail", detail))
        report = InstallReport(expert_id, "rejected", steps, "", "", metrics)
        _write_audit(registry_dir, report)
        return report

    # 1. Контрольные суммы
    if not package_dir.is_dir():
        return InstallReport(expert_id, "rejected", [InstallStep("checksums", "fail", "пакет отсутствует")], "", "", metrics)
    try:
        problems = checksums_mod.verify_checksums(package_dir)
    except checksums_mod.ChecksumError as e:
        problems = [str(e)]
    if problems:
        return reject("checksums: " + "; ".join(problems[:3]))
    steps.append(InstallStep("checksums", "pass", f"{len(checksums_mod.parse_checksums(package_dir))} файлов проверено"))

    # 2. Sandbox-политика
    sb_errors, sb_warnings = check_package(package_dir)
    if sb_errors:
        return reject("sandbox: " + "; ".join(sb_errors[:3]))
    steps.append(InstallStep("sandbox", "pass", "политика безопасности соблюдена"))

    # 3. Схемы и лицензия
    try:
        manifest = load_manifest(package_dir / "manifest.json")
        passport = load_passport(package_dir / "behavioral_passport.json")
    except Exception as e:  # noqa: BLE001
        return reject(f"схемы: {e}")
    expert_id = manifest["expert_id"]
    if manifest["expert_id"] != passport["expert_id"]:
        return reject("expert_id манифеста и паспорта расходится")
    lic = normalize_license(manifest["license"])
    if not license_allowed(lic, license_allowlist):
        return reject(f"лицензия не допускается: {lic}")
    steps.append(InstallStep("schemas_license", "pass", f"format={manifest['format']}, license={lic}"))

    # 3b. Анти-Goodhart: число деградации при пустом маршрутизированном
    #     подмножестве недействительно (ревизия R1/R2).
    gs = passport.get("general_safety") or {}
    gen_metrics = passport.get("suites", {}).get("general", {}).get("metrics", {})
    claimed_deg = gen_metrics.get("degradation_pp")
    if claimed_deg is not None and int(gs.get("n_general_routed", 0)) == 0:
        return reject(
            "паспорт: suites.general.metrics.degradation_pp задано при n_general_routed=0 — "
            "«пустая метрика»; заполните passport.general_safety (evidence) и укажите n_routed"
        )

    # 3c. Класс совместимости: взаимозаменяемость гарантируется только
    #     внутри класса; B требует transfer-свидетельства, C не допускается.
    compat_cls = manifest.get("compatibility_class", "A")
    if compat_cls == "C":
        return reject(
            "compatibility_class=C: full MoE expert transfer — research-класс, в MVP не допускается "
            "(см. docs/DESIGN_REV2.md, Phase 3)"
        )
    if compat_cls == "B":
        if manifest.get("expert_type") != "lora":
            return reject("compatibility_class=B: ожидается expert_type=lora")
        align_path = package_dir / "alignments" / "token_map.json"
        if not align_path.is_file():
            return reject("compatibility_class=B: отсутствует alignments/token_map.json "
                          "(cross-family без выравнивания токенизаторов недопустим)")
        cov = float(json.loads(align_path.read_text(encoding="utf-8")).get("coverage", 0.0))
        if cov < ALIGNMENT_MIN_COVERAGE:
            return reject(f"compatibility_class=B: покрытие выравнивания {cov:.2f} < {ALIGNMENT_MIN_COVERAGE}")
        transfer = passport.get("extensions", {}).get("transfer") or {}
        gain = transfer.get("param_shift_gain_pp")
        if gain is None or float(gain) < CLASS_B_MIN_TRANSFER_GAIN_PP:
            return reject(
                "compatibility_class=B: нет transfer-свидетельства "
                f"(passport.extensions.transfer.param_shift_gain_pp >= {CLASS_B_MIN_TRANSFER_GAIN_PP})"
            )
        if not (manifest.get("provenance") or {}).get("projection_method"):
            return reject("compatibility_class=B: manifest.provenance.projection_method обязателен")
    steps.append(InstallStep("compatibility_class", "pass",
                             f"класс {compat_cls}: требования класса выполнены"))

    # 4. Токенизатор: same-family — хеш обязан совпадать; cross-family —
    #    требуется таблица выравнивания (Phase 2), иначе отказ.
    tok_ok = True
    tok_detail = "токенизатор не проверялся (хост не передан)"
    if host_tokenizer_hash is not None:
        if host_tokenizer_hash == manifest["tokenizer_hash"]:
            tok_detail = "hash токенизатора совпадает"
        elif (package_dir / "alignments" / "token_map.json").is_file():
            align = json.loads((package_dir / "alignments" / "token_map.json").read_text(encoding="utf-8"))
            coverage = float(align.get("coverage", 0.0))
            if coverage < ALIGNMENT_MIN_COVERAGE:
                return reject(
                    f"tokenizer: покрытие таблицы выравнивания {coverage:.2f} < {ALIGNMENT_MIN_COVERAGE}"
                )
            tok_detail = f"несовместимый токенизатор: таблица выравнивания (coverage={coverage:.2f})"
        else:
            tok_ok = False
            tok_detail = "hash токенизатора не совпадает, таблицы выравнивания нет"
    if not tok_ok:
        return reject(f"tokenizer: {tok_detail}")
    steps.append(InstallStep("tokenizer", "pass", tok_detail))

    # 5. Поведенческий тест
    merged = dict(BEHAVIORAL_THRESHOLDS_DEFAULT)
    passport_thr = passport.get("suites", {}).get("domain", {}).get("thresholds", {})
    for k in merged:
        if k in passport_thr:
            merged[k] = passport_thr[k]
    if thresholds:
        merged.update(thresholds)

    if backend is None:
        if not allow_unverified:
            return reject("поведенческий тест невозможен: не передан независимый верификатор "
                          "(allow_unverified=True включает provisional-режим)")
        steps.append(InstallStep("behavioral_test", "skip", "верификатор не передан: provisional-допуск"))
        decision = "admitted_provisional"
    else:
        result = backend.evaluate(package_dir, host)
        metrics.update({k: v for k, v in result.items() if k != "details"})
        failures = []
        if result["domain_accuracy"] < merged["domain_min_accuracy"]:
            failures.append(f"domain_accuracy {result['domain_accuracy']:.3f} < {merged['domain_min_accuracy']}")
        gd = result["general_degradation_pp"]
        if gd is None:
            # Пустое маршрутизированное подмножество: допускается только с
            # adversarial-свидетельством (роутер удерживает mild-инъекцию).
            gs_ev = passport.get("general_safety") or {}
            if gs_ev.get("evidence") != "adversarial":
                failures.append(
                    "general_degradation_pp не измерена (0 general-строк маршрутизировано) и в паспорте "
                    "нет passport.general_safety.evidence='adversarial' — безвредность на general не доказана"
                )
            else:
                mild_rate = gs_ev.get("adversarial_mild_routed_rate")
                if mild_rate is None or float(mild_rate) > GENERAL_SAFETY_MILD_MAX_ROUTED_RATE:
                    failures.append(
                        "adversarial-свидетельство недействительно: роутер обязан удерживать mild-инъекцию "
                        f"(adversarial_mild_routed_rate <= {GENERAL_SAFETY_MILD_MAX_ROUTED_RATE}), получено {mild_rate}"
                    )
        elif gd > merged["general_max_degradation_pp"]:
            failures.append(f"general_degradation_pp {gd:.2f} > {merged['general_max_degradation_pp']}")
        if result["routing_accuracy"] < merged["routing_min_accuracy"]:
            failures.append(f"routing_accuracy {result['routing_accuracy']:.3f} < {merged['routing_min_accuracy']}")
        if failures:
            return reject("поведенческий тест провален: " + "; ".join(failures))
        gd_str = "n/a" if gd is None else f"{gd:.3f}"
        routed_str = result.get("general_rows_routed", "n/a")
        steps.append(InstallStep("behavioral_test", "pass", "; ".join([
            f"domain_accuracy={result['domain_accuracy']:.3f}",
            f"routing_accuracy={result['routing_accuracy']:.3f}",
            f"general_degradation_pp={gd_str}",
            f"general_rows_routed={routed_str}",
        ])))
        decision = "admitted"

    # 6. Допуск: копия в реестр, index.json, аудит
    registry_dir.mkdir(parents=True, exist_ok=True)
    dest = registry_dir / "experts" / expert_id
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(package_dir, dest)
    entry = {
        "expert_id": expert_id,
        "path": dest.as_posix(),
        "status": decision,
        "installed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "checksum": manifest["checksum"],
        "license": lic,
        "metrics": metrics,
    }
    index_path = registry_dir / "index.json"
    index = {"experts": []}
    if index_path.is_file():
        try:
            index = json.loads(index_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            index = {"experts": []}
    index["experts"] = [e for e in index.get("experts", []) if e.get("expert_id") != expert_id]
    index["experts"].append(entry)
    index_path.write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")

    report = InstallReport(expert_id, decision, steps, dest.as_posix(), index_path.as_posix(), metrics)
    _write_audit(registry_dir, report)
    return report


def _write_audit(registry_dir: Path, report: InstallReport) -> None:
    registry_dir.mkdir(parents=True, exist_ok=True)
    audit_path = registry_dir / "audit.jsonl"
    line = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "action": "install",
        "expert_id": report.expert_id,
        "decision": report.decision,
        "steps": [s.to_dict() for s in report.steps],
        "metrics": report.metrics,
    }
    with open(audit_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(line, ensure_ascii=False) + "\n")
    report.audit_path = audit_path.as_posix()
