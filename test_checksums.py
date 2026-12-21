"""Контрольные суммы: запись, проверка, обнаружение подмены."""

from __future__ import annotations

import pytest

from uea.core import checksums
from uea.errors import ChecksumError


def test_write_and_verify_roundtrip(demo_env):
    pkg = demo_env["package"]
    assert checksums.verify_checksums(pkg) == []


def test_tamper_detection(demo_env, tmp_path):
    import shutil

    copy = tmp_path / "tampered"
    shutil.copytree(demo_env["package"], copy)
    weights = copy / "weights.safetensors"
    data = bytearray(weights.read_bytes())
    data[0] ^= 0xFF
    weights.write_bytes(bytes(data))
    problems = checksums.verify_checksums(copy)
    assert any("weights.safetensors" in p for p in problems)


def test_unlisted_file_detected(demo_env, tmp_path):
    import shutil

    copy = tmp_path / "extra"
    shutil.copytree(demo_env["package"], copy)
    (copy / "stowaway.txt").write_text("hi", encoding="utf-8")
    assert any("stowaway.txt" in p for p in checksums.verify_checksums(copy))


def test_missing_file_detected(demo_env, tmp_path):
    import shutil

    copy = tmp_path / "missing"
    shutil.copytree(demo_env["package"], copy)
    (copy / "LICENSE").unlink()
    assert any("LICENSE" in p for p in checksums.verify_checksums(copy))


def test_unsafe_path_rejected(tmp_path):
    (tmp_path / checksums.CHECKSUMS_NAME).write_text(f"{'a' * 64}  ../evil\n", encoding="utf-8")
    with pytest.raises(ChecksumError):
        checksums.parse_checksums(tmp_path)


def test_absolute_path_rejected(tmp_path):
    (tmp_path / checksums.CHECKSUMS_NAME).write_text(f"{'a' * 64}  /etc/passwd\n", encoding="utf-8")
    with pytest.raises(ChecksumError):
        checksums.parse_checksums(tmp_path)
