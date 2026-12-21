"""Установочный протокол: допуск/отказ, аудит, реестр."""

from __future__ import annotations

import json
import shutil

import pytest

from uea.core.installer import (
    BEHAVIORAL_THRESHOLDS_DEFAULT,
    InstallReport,
    SyntheticVerifierBackend,
    install_package,
)


def test_install_admitted_with_verifier(demo_env, tmp_path):
    registry = tmp_path / "registry"
    report = install_package(
        demo_env["package"], registry,
        backend=SyntheticVerifierBackend(demo_env["host"]),
        host=demo_env["host"],
        host_tokenizer_hash=demo_env["host"].tokenizer_hash,
    )
    assert report.ok and report.decision == "admitted", report.to_dict()
    index = json.loads((registry / "index.json").read_text(encoding="utf-8"))
    assert any(e["expert_id"] == report.expert_id for e in index["experts"])
    audit_lines = (registry / "audit.jsonl").read_text(encoding="utf-8").strip().splitlines()
    last = json.loads(audit_lines[-1])
    assert last["decision"] == "admitted"
    assert {s["step"] for s in last["steps"]} >= {"checksums", "sandbox", "schemas_license", "tokenizer", "behavioral_test"}
    # metrics в аудит-логе
    assert last["metrics"]["domain_accuracy"] >= BEHAVIORAL_THRESHOLDS_DEFAULT["domain_min_accuracy"]


def test_install_rejected_without_verifier(demo_env, tmp_path):
    report = install_package(demo_env["package"], tmp_path / "reg")
    assert report.decision == "rejected"
    assert any("верификатор" in s.detail for s in report.steps)


def test_install_provisional_with_flag(demo_env, tmp_path):
    report = install_package(demo_env["package"], tmp_path / "reg", allow_unverified=True)
    assert report.decision == "admitted_provisional"
    audit = json.loads((tmp_path / "reg" / "audit.jsonl").read_text(encoding="utf-8").strip().splitlines()[-1])
    assert audit["decision"] == "admitted_provisional"


def test_install_rejected_on_bad_checksums(demo_env, tmp_path):
    copy = tmp_path / "broken"
    shutil.copytree(demo_env["package"], copy)
    (copy / "LICENSE").write_text("mutated", encoding="utf-8")
    report = install_package(copy, tmp_path / "reg")
    assert report.decision == "rejected"
    assert "checksums" in report.steps[0].detail


def test_install_rejected_on_bad_license(demo_env, tmp_path):
    import json

    from uea.core import checksums as cs

    copy = tmp_path / "badlic"
    shutil.copytree(demo_env["package"], copy)
    m = json.loads((copy / "manifest.json").read_text(encoding="utf-8"))
    m["license"] = "Proprietary-EULA"
    (copy / "manifest.json").write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")
    cs.write_checksums(copy)
    report = install_package(copy, tmp_path / "reg", backend=SyntheticVerifierBackend(demo_env["host"]), host=demo_env["host"])
    assert report.decision == "rejected"
    assert any("лицензия" in s.detail for s in report.steps)


def test_install_rejected_on_low_behavioral_score(demo_env, tmp_path):
    class StrictBackend:
        def evaluate(self, package_dir, host=None):
            return {"domain_accuracy": 0.5, "general_degradation_pp": 0.0, "routing_accuracy": 1.0, "details": {}}

    report = install_package(
        demo_env["package"], tmp_path / "reg",
        backend=StrictBackend(), host=demo_env["host"],
        host_tokenizer_hash=demo_env["host"].tokenizer_hash,
    )
    assert report.decision == "rejected"
    assert any("domain_accuracy" in s.detail for s in report.steps)


def test_install_rejected_on_tokenizer_mismatch(demo_env, tmp_path):
    report = install_package(
        demo_env["package"], tmp_path / "reg",
        backend=SyntheticVerifierBackend(demo_env["host"]), host=demo_env["host"],
        host_tokenizer_hash="sha256:" + "1" * 64,
    )
    assert report.decision == "rejected"
    assert any("токенизатор" in s.detail for s in report.steps)


def test_reinstall_replaces_registry_entry(demo_env, tmp_path):
    registry = tmp_path / "reg"
    for _ in range(2):
        report = install_package(
            demo_env["package"], registry,
            backend=SyntheticVerifierBackend(demo_env["host"]), host=demo_env["host"],
            host_tokenizer_hash=demo_env["host"].tokenizer_hash,
        )
        assert report.ok
    index = json.loads((registry / "index.json").read_text(encoding="utf-8"))
    assert len([e for e in index["experts"] if e["expert_id"] == report.expert_id]) == 1
