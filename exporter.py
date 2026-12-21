"""Exporter: упаковка эксперта в формат moe-expert/1 и загрузка пакета."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from uea.core import checksums as checksums_mod
from uea.core.manifest import MANIFEST_FORMAT, schema_errors
from uea.errors import ChecksumError, PackageError, SchemaError
from uea.packaging import sft

DEFAULT_LICENSE_HEADER = "License: MIT (см. LICENSE в корне пакета)"


@dataclass
class LoadedPackage:
    path: Path
    manifest: dict
    passport: dict
    tensors: dict
    domain_tests: list[dict]
    compatibility_tests: list[dict]
    license_text: str
    vocab: dict | None


def pack_expert(
    out_dir,
    manifest: dict,
    passport: dict,
    tensors: dict,
    domain_tests: list[dict],
    compatibility_tests: list[dict],
    license_text: str,
    vocab: list[str] | None = None,
) -> Path:
    """Собрать пакет moe-expert/1 и посчитать CHECKSUMS.

    Порядок записи важен: vocab.json → weights.safetensors (из него берётся
    manifest.checksum) → manifest.json → паспорт/тесты/LICENSE → CHECKSUMS.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if manifest.get("format") != MANIFEST_FORMAT:
        raise PackageError(f"manifest.format должен быть {MANIFEST_FORMAT}")

    if vocab is not None:
        vocab_bytes = json.dumps({"tokens": list(vocab)}, ensure_ascii=False).encode("utf-8")
        (out_dir / "vocab.json").write_bytes(vocab_bytes)
        if "tokenizer_hash" not in manifest or not manifest.get("tokenizer_hash"):
            import hashlib

            manifest["tokenizer_hash"] = "sha256:" + hashlib.sha256(vocab_bytes).hexdigest()

    sft.save(out_dir / "weights.safetensors", tensors)
    manifest = dict(manifest)
    manifest["checksum"] = "sha256:" + checksums_mod.sha256_file(out_dir / "weights.safetensors")

    # Валидация после подстановки checksum — схема требует полный хеш.
    errs = schema_errors(manifest, "manifest")
    if errs:
        raise SchemaError("манифест не прошёл схему: " + "; ".join(errs[:5]))
    errs = schema_errors(passport, "behavioral_passport")
    if errs:
        raise SchemaError("паспорт не прошёл схему: " + "; ".join(errs[:5]))

    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "behavioral_passport.json").write_text(
        json.dumps(passport, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    tests_dir = out_dir / "tests"
    tests_dir.mkdir(exist_ok=True)
    (tests_dir / "domain_tests.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in domain_tests) + "\n", encoding="utf-8"
    )
    (tests_dir / "compatibility_tests.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in compatibility_tests) + "\n", encoding="utf-8"
    )
    (out_dir / "LICENSE").write_text(license_text.strip() or DEFAULT_LICENSE_HEADER, encoding="utf-8")
    checksums_mod.write_checksums(out_dir)
    return out_dir


def load_package(package_dir) -> LoadedPackage:
    """Загрузить пакет с проверкой checksum весов."""
    package_dir = Path(package_dir)
    from uea.core.manifest import load_manifest, load_passport

    manifest = load_manifest(package_dir / "manifest.json")
    passport = load_passport(package_dir / "behavioral_passport.json")
    tensors = sft.load(package_dir / "weights.safetensors")
    actual = "sha256:" + checksums_mod.sha256_file(package_dir / "weights.safetensors")
    if manifest.get("checksum") != actual:
        raise ChecksumError(f"manifest.checksum != sha256(weights.safetensors): {package_dir}")

    domain_tests = _read_jsonl(package_dir / "tests" / "domain_tests.jsonl")
    compatibility_tests = _read_jsonl(package_dir / "tests" / "compatibility_tests.jsonl")
    license_text = (package_dir / "LICENSE").read_text(encoding="utf-8", errors="replace")
    vocab = None
    if (package_dir / "vocab.json").is_file():
        vocab = json.loads((package_dir / "vocab.json").read_text(encoding="utf-8"))
    return LoadedPackage(
        path=package_dir,
        manifest=manifest,
        passport=passport,
        tensors=tensors,
        domain_tests=domain_tests,
        compatibility_tests=compatibility_tests,
        license_text=license_text,
        vocab=vocab,
    )


def _read_jsonl(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows
