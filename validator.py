"""Валидатор пакета moe-expert/1: структура, схемы, checksums, лицензия, тесты."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from uea.core import checksums as checksums_mod
from uea.core.manifest import (
    MANIFEST_FORMAT,
    license_allowed,
    load_schema,
    normalize_license,
    schema_errors,
)
from uea.security.sandbox import check_package


@dataclass
class ValidationResult:
    ok: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    details: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"ok": self.ok, "errors": self.errors, "warnings": self.warnings, "details": self.details}


def _load_jsonl(path: Path) -> tuple[list[dict], list[str]]:
    rows, errs = [], []
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as e:
        return [], [f"{path.name}: не читается ({e})"]
    for lineno, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as e:
            errs.append(f"{path.name}:{lineno}: некорректный JSON ({e})")
            continue
        if not isinstance(obj, dict):
            errs.append(f"{path.name}:{lineno}: строка не объект")
            continue
        rows.append(obj)
    return rows, errs


def validate_package(root, allowed_licenses=None, check_weights: bool = True) -> ValidationResult:
    """Полная проверка пакета эксперта перед установкой.

    Порядок: структура/sandbox → схемы → согласованность → checksums →
    лицензия → тест-сьюты → веса.
    """
    root = Path(root)
    errors: list[str] = []
    warnings: list[str] = []
    details: dict = {}

    sb_errors, sb_warnings = check_package(root)
    errors.extend(sb_errors)
    warnings.extend(sb_warnings)

    manifest = None
    passport = None

    if (root / "manifest.json").is_file():
        try:
            manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            errors.append(f"manifest.json: некорректный JSON ({e})")
        else:
            errors.extend(schema_errors(manifest, "manifest"))
            if manifest.get("format") != MANIFEST_FORMAT:
                errors.append(f"manifest.format != {MANIFEST_FORMAT}")
            lic = normalize_license(str(manifest.get("license", "")))
            details["license"] = lic
            if not license_allowed(lic, allowed_licenses):
                errors.append(f"лицензия не входит в список допускаемых: {lic!r}")
    elif "manifest.json: обязательный файл отсутствует" not in errors:
        errors.append("manifest.json: обязательный файл отсутствует")

    if (root / "behavioral_passport.json").is_file():
        try:
            passport = json.loads((root / "behavioral_passport.json").read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            errors.append(f"behavioral_passport.json: некорректный JSON ({e})")
        else:
            errors.extend(schema_errors(passport, "behavioral_passport"))
    elif "behavioral_passport.json: обязательный файл отсутствует" not in errors:
        errors.append("behavioral_passport.json: обязательный файл отсутствует")

    if manifest is not None and passport is not None:
        if manifest.get("expert_id") != passport.get("expert_id"):
            errors.append(
                f"expert_id расходится: manifest={manifest.get('expert_id')!r}, "
                f"passport={passport.get('expert_id')!r}"
            )
        dom = passport.get("suites", {}).get("domain", {})
        acc = dom.get("metrics", {}).get("accuracy")
        if acc is not None and acc < 0.5:
            warnings.append(f"низкая доменная точность в паспорте: {acc}")

        # Классы совместимости: взаимозаменяемость только внутри класса.
        compat_cls = manifest.get("compatibility_class")
        if compat_cls == "C":
            errors.append("compatibility_class=C: full MoE expert transfer — research-класс, в MVP не допускается")
        elif compat_cls == "B":
            if not (root / "alignments" / "token_map.json").is_file():
                errors.append("compatibility_class=B: отсутствует alignments/token_map.json")
            transfer = (passport.get("extensions") or {}).get("transfer") or {}
            gain = transfer.get("param_shift_gain_pp")
            if gain is None or float(gain) < 10.0:
                errors.append("compatibility_class=B: нет transfer-свидетельства "
                              "(passport.extensions.transfer.param_shift_gain_pp >= 10.0)")

        # Анти-Goodhart: деградация без маршрутизированного подмножества
        # недействительна (ревизия R1/R2).
        gs = passport.get("general_safety") or {}
        gen_metrics = passport.get("suites", {}).get("general", {}).get("metrics", {})
        if gen_metrics.get("degradation_pp") is not None and int(gs.get("n_general_routed", 0)) == 0:
            errors.append(
                "«пустая метрика»: suites.general.metrics.degradation_pp задано при "
                "n_general_routed=0 — заполните passport.general_safety"
            )

    if (root / "CHECKSUMS").is_file():
        cs_problems = checksums_mod.verify_checksums(root)
        errors.extend(cs_problems)
        details["checksums_files"] = len(checksums_mod.parse_checksums(root)) if not cs_problems else None

    if (root / "LICENSE").is_file():
        lic_text = (root / "LICENSE").read_text(encoding="utf-8", errors="replace").strip()
        if len(lic_text) < 20:
            errors.append("LICENSE пуст или слишком короткий")

    for name in ("domain_tests", "compatibility_tests"):
        path = root / "tests" / f"{name}.jsonl"
        if not path.is_file():
            continue  # уже отмечено sandbox-проверкой
        rows, errs = _load_jsonl(path)
        errors.extend(errs)
        details[f"{name}_rows"] = len(rows)
        if not rows:
            errors.append(f"{name}.jsonl пуст")
        for i, row in enumerate(rows, 1):
            if name == "domain_tests":
                if not isinstance(row.get("tokens"), list) or "expected_intent" not in row:
                    errors.append(f"domain_tests.jsonl:{i}: нет tokens/expected_intent")
            else:
                if not isinstance(row.get("expect"), dict):
                    errors.append(f"compatibility_tests.jsonl:{i}: нет expect")
                    break

    if check_weights and (root / "weights.safetensors").is_file():
        try:
            from uea.packaging.sft import load as sft_load

            tensors = sft_load(root / "weights.safetensors")
            if not tensors:
                errors.append("weights.safetensors не содержит тензоров")
            else:
                import numpy as np

                nonfinite = [k for k, v in tensors.items() if not np.all(np.isfinite(v))]
                if nonfinite:
                    errors.append(f"нефининые значения в тензорах: {', '.join(nonfinite[:5])}")
                details["tensors"] = {k: list(v.shape) for k, v in tensors.items()}
        except Exception as e:  # noqa: BLE001 — любая ошибка чтения весов = отказ
            errors.append(f"weights.safetensors не читается: {e}")

    ok = not errors
    return ValidationResult(ok=ok, errors=errors, warnings=warnings, details=details)
