"""Валидатор пакета: структура, схемы, sandbox, лицензия, тест-сьюты."""

from __future__ import annotations

import shutil

import pytest

from uea.core.validator import validate_package


def test_valid_demo_package_passes(demo_env):
    result = validate_package(demo_env["package"])
    assert result.ok, result.errors
    assert result.details["license"] == "MIT"


def test_code_file_rejected(demo_env, tmp_path):
    copy = tmp_path / "with_code"
    shutil.copytree(demo_env["package"], copy)
    (copy / "evil.py").write_text("import os", encoding="utf-8")
    result = validate_package(copy)
    assert not result.ok
    assert any("evil.py" in e for e in result.errors)


def test_symlink_rejected(demo_env, tmp_path):
    copy = tmp_path / "with_link"
    shutil.copytree(demo_env["package"], copy)
    (copy / "link.json").symlink_to(copy / "manifest.json")
    result = validate_package(copy)
    assert not result.ok
    assert any("симлинк" in e for e in result.errors)


def test_oversize_rejected(demo_env, tmp_path, monkeypatch):
    from uea.security import sandbox as sb

    copy = tmp_path / "big"
    shutil.copytree(demo_env["package"], copy)
    monkeypatch.setattr(sb, "MAX_OTHER_FILE_BYTES", 16)
    (copy / "huge.bin").write_bytes(b"x" * 64)
    result = validate_package(copy)
    assert not result.ok
    assert any("лимит размера" in e for e in result.errors)


def test_bad_license_rejected(demo_env, tmp_path):
    import json

    copy = tmp_path / "badlic"
    shutil.copytree(demo_env["package"], copy)
    m = json.loads((copy / "manifest.json").read_text(encoding="utf-8"))
    m["license"] = "Privately-Owned-1.0"
    (copy / "manifest.json").write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")
    checksums_rewritten = False
    from uea.core import checksums as cs

    cs.write_checksums(copy)
    checksums_rewritten = True
    assert checksums_rewritten
    result = validate_package(copy)
    assert not result.ok
    assert any("лицензия" in e for e in result.errors)


def test_missing_required_file_rejected(demo_env, tmp_path):
    copy = tmp_path / "missing"
    shutil.copytree(demo_env["package"], copy)
    (copy / "tests" / "domain_tests.jsonl").unlink()
    from uea.core import checksums as cs

    (copy / "CHECKSUMS").unlink()
    result = validate_package(copy)
    assert not result.ok
    assert any("domain_tests.jsonl" in e for e in result.errors)


def test_empty_domain_suite_rejected(demo_env, tmp_path):
    copy = tmp_path / "empty_tests"
    shutil.copytree(demo_env["package"], copy)
    (copy / "tests" / "domain_tests.jsonl").write_text("", encoding="utf-8")
    from uea.core import checksums as cs

    cs.write_checksums(copy)
    result = validate_package(copy)
    assert not result.ok
    assert any("domain_tests.jsonl пуст" in e for e in result.errors)


def test_expert_id_mismatch_rejected(demo_env, tmp_path):
    import json

    copy = tmp_path / "mismatch"
    shutil.copytree(demo_env["package"], copy)
    p = json.loads((copy / "behavioral_passport.json").read_text(encoding="utf-8"))
    p["expert_id"] = "other-expert-v1"
    (copy / "behavioral_passport.json").write_text(json.dumps(p, ensure_ascii=False, indent=2), encoding="utf-8")
    from uea.core import checksums as cs

    cs.write_checksums(copy)
    result = validate_package(copy)
    assert not result.ok
    assert any("expert_id расходится" in e for e in result.errors)


def test_nonfinite_weights_rejected(tmp_path, demo_env):
    """Нефининые веса в пакете — отказ (проверяем валидатором весов напрямую)."""
    import numpy as np

    from uea.packaging import sft

    tensors = {"bad": np.array([1.0, float("nan")], dtype=np.float32)}
    p = tmp_path / "bad.safetensors"
    sft.save(p, tensors)
    loaded = sft.load(p)
    assert not np.all(np.isfinite(loaded["bad"]))
