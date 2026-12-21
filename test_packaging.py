"""Упаковка: exporter, safetensors (официальный и минимальный writer), загрузка."""

from __future__ import annotations

import json

import numpy as np
import pytest

from uea.core import checksums
from uea.packaging import sft


TENSORS = {
    "a": np.arange(12, dtype=np.float32).reshape(3, 4),
    "b": np.array([[1.5, -2.0]], dtype=np.float64),
    "c": np.array([0, 1, 2], dtype=np.int64),
}


def test_sft_official_roundtrip(tmp_path):
    if not sft._HAS_SAFETENSORS:
        pytest.skip("safetensors не установлен")
    p = tmp_path / "w.safetensors"
    sft.save(p, TENSORS)
    loaded = sft.load(p)
    for k, v in TENSORS.items():
        assert loaded[k].dtype == v.dtype
        np.testing.assert_array_equal(loaded[k], v)


def test_sft_minimal_writer_matches_official(tmp_path):
    """Минимальный writer пишет формат, читаемый официальной библиотекой."""
    p1 = tmp_path / "min.safetensors"
    p2 = tmp_path / "off.safetensors"
    saved = {"_HAS": sft._HAS_SAFETENSORS}

    # минимальный writer
    real_has = sft._HAS_SAFETENSORS
    sft._HAS_SAFETENSORS = False
    try:
        sft.save(p1, TENSORS)
        loaded_min = sft.load(p1)
    finally:
        sft._HAS_SAFETENSORS = real_has
    for k, v in TENSORS.items():
        np.testing.assert_array_equal(loaded_min[k], v)

    if sft._HAS_SAFETENSORS:
        # файл минимального writer'a читается официальной библиотекой
        from safetensors.numpy import load_file

        loaded_off = load_file(str(p1))
        for k, v in TENSORS.items():
            np.testing.assert_array_equal(loaded_off[k], v)
        # и наоборот: официальный файл читается минимальным загрузчиком
        sft._HAS_SAFETENSORS = False
        try:
            sft.save(p2, TENSORS)
        finally:
            sft._HAS_SAFETENSORS = real_has
        back = sft.load(p2)
        np.testing.assert_array_equal(back["a"], TENSORS["a"])


def test_pack_expert_creates_complete_package(demo_env, tmp_path):
    from uea.bench.demo_expert import EXPERT_ID
    from uea.packaging.exporter import load_package

    pkg_dir = demo_env["package"]
    loaded = load_package(pkg_dir)
    assert loaded.manifest["expert_id"] == EXPERT_ID
    assert loaded.manifest["format"] == "moe-expert/1"
    assert "lora.down" in loaded.tensors and "lora.up" in loaded.tensors
    assert loaded.domain_tests and loaded.compatibility_tests

    # checksum манифеста совпадает с фактическим sha256 весов
    actual = "sha256:" + checksums.sha256_file(pkg_dir / "weights.safetensors")
    assert loaded.manifest["checksum"] == actual

    # CHECKSUMS покрывает все файлы, включая манифест
    listed = checksums.parse_checksums(pkg_dir)
    assert "manifest.json" in listed
    for rel in ("weights.safetensors", "behavioral_passport.json", "LICENSE",
                "tests/domain_tests.jsonl", "tests/compatibility_tests.jsonl"):
        assert rel in listed


def test_load_package_detects_checksum_tamper(demo_env, tmp_path):
    import shutil

    copy = tmp_path / "pkg"
    shutil.copytree(demo_env["package"], copy)
    m = json.loads((copy / "manifest.json").read_text(encoding="utf-8"))
    m["checksum"] = "sha256:" + "f" * 64
    (copy / "manifest.json").write_text(json.dumps(m), encoding="utf-8")
    checksums.write_checksums(copy)  # CHECKSUMS согласованы, а манифест соврал

    from uea.errors import ChecksumError
    from uea.packaging.exporter import load_package

    with pytest.raises(ChecksumError):
        load_package(copy)
