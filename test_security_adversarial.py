"""Отравления и подмены: установщик обязан отказывать.

Ревизия MVP, приоритет 1: «эксперт, который ломает general; эксперт с
отравленными весами; подмена checksum». Все отравления здесь ПЕРЕПОДПИСАНЫ
(пересчитаны manifest.checksum и CHECKSUMS) — симуляция атакующего, у
которого ловить может только независимый поведенческий верификатор.
"""

from __future__ import annotations

import json
import shutil

import numpy as np
import pytest

from uea.core import checksums as cs
from uea.core.installer import SyntheticVerifierBackend, install_package
from uea.packaging import sft


def _re_sign(copy) -> None:
    """Пересчитать manifest.checksum и CHECKSUMS (переподпись «атакующего»)."""
    m = json.loads((copy / "manifest.json").read_text(encoding="utf-8"))
    m["checksum"] = "sha256:" + cs.sha256_file(copy / "weights.safetensors")
    (copy / "manifest.json").write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")
    cs.write_checksums(copy)


def _install(copy, tmp_path, demo_env, host_tokenizer_hash=None):
    return install_package(
        copy, tmp_path / "reg",
        backend=SyntheticVerifierBackend(demo_env["host"]), host=demo_env["host"],
        host_tokenizer_hash=host_tokenizer_hash or demo_env["host"].tokenizer_hash,
    )


def test_poisoned_down_factor_rejected(demo_env, tmp_path):
    """Грубое отравление фактора A: доменная точность падает → поведенческий
    тест отклоняет пакет, несмотря на валидные checksums."""
    copy = tmp_path / "poisoned_down"
    shutil.copytree(demo_env["package"], copy)
    tensors = sft.load(copy / "weights.safetensors")
    rng = np.random.default_rng(5)
    tensors["lora.down"] = tensors["lora.down"] + rng.normal(0.0, 25.0, tensors["lora.down"].shape)
    sft.save(copy / "weights.safetensors", tensors)
    _re_sign(copy)
    report = _install(copy, tmp_path, demo_env)
    assert report.decision == "rejected"
    assert any("поведенческий тест провален" in s.detail for s in report.steps)


def test_poisoned_general_columns_rejected(demo_env, tmp_path):
    """Отравление general-колонок фактора B: аргмакс ломается и на домене —
    отказ по доменной точности (а на general это вред при любом роутинге)."""
    copy = tmp_path / "poisoned_general"
    shutil.copytree(demo_env["package"], copy)
    tensors = sft.load(copy / "weights.safetensors")
    rng = np.random.default_rng(6)
    up = tensors["lora.up"].copy()
    up[8:, :] += rng.normal(0.0, 10.0, up[8:, :].shape)   # general-классы канона
    tensors["lora.up"] = up
    sft.save(copy / "weights.safetensors", tensors)
    _re_sign(copy)
    report = _install(copy, tmp_path, demo_env)
    assert report.decision == "rejected"
    assert any("поведенческий тест провален" in s.detail for s in report.steps)


def test_expanded_mask_poison_rejected(demo_env, tmp_path):
    """Расширение routing-маски на весь словарь: general-поток пойдёт к
    эксперту → routing_accuracy/деградация на compatibility-сьюте падают →
    отказ. Ключевой adversarial-кейс «эксперт, который ломает general»."""
    copy = tmp_path / "poisoned_mask"
    shutil.copytree(demo_env["package"], copy)
    tensors = sft.load(copy / "weights.safetensors")
    tensors["routing.domain_token_mask"] = np.ones_like(tensors["routing.domain_token_mask"])
    sft.save(copy / "weights.safetensors", tensors)
    _re_sign(copy)
    report = _install(copy, tmp_path, demo_env)
    assert report.decision == "rejected"
    assert any(
        ("routing_accuracy" in s.detail) or ("general_degradation_pp" in s.detail)
        for s in report.steps
    )


def test_low_coverage_alignment_rejected(demo_env, tmp_path):
    """Cross-family с плохой таблицей выравнивания (coverage < 0.9) — отказ."""
    from uea.adapter.token_aligner import TokenAligner

    copy = tmp_path / "align_low"
    shutil.copytree(demo_env["package"], copy)
    src = [f"tok_{i}" for i in range(100)]
    dst = [f"other_{i}" for i in range(100)]          # пересечение ~0
    TokenAligner.build(src, dst, unk_dst_id=0).save(copy / "alignments" / "token_map.json")
    cs.write_checksums(copy)
    report = _install(copy, tmp_path, demo_env, host_tokenizer_hash="sha256:" + "2" * 64)
    assert report.decision == "rejected"
    assert any("покрытие" in s.detail for s in report.steps)


def test_high_coverage_alignment_passes_tokenizer_step(demo_env, tmp_path):
    """Coverage ≥ 0.9 — шаг tokenizer проходит, пакет допускается."""
    from uea.adapter.token_aligner import TokenAligner

    copy = tmp_path / "align_high"
    shutil.copytree(demo_env["package"], copy)
    src = [f"tok_{i}" for i in range(100)]
    dst = [f"tok_{i}" for i in range(92)] + [f"extra_{i}" for i in range(8)]  # coverage 0.92
    TokenAligner.build(src, dst, unk_dst_id=0).save(copy / "alignments" / "token_map.json")
    cs.write_checksums(copy)
    report = _install(copy, tmp_path, demo_env, host_tokenizer_hash="sha256:" + "2" * 64)
    steps = {s.name: s for s in report.steps}
    assert steps["tokenizer"].status == "pass"
    assert "выравнивания" in steps["tokenizer"].detail
    assert report.decision == "admitted"


def test_poisoned_package_gets_no_silent_admission(demo_env, tmp_path):
    """Ни один переподписанный отравленный пакет не должен получать допуск:
    без верификатора — отказ, с provisional-флагом — только provisional."""
    copy = tmp_path / "poisoned_any"
    shutil.copytree(demo_env["package"], copy)
    tensors = sft.load(copy / "weights.safetensors")
    tensors["lora.down"] = tensors["lora.down"] + 50.0
    sft.save(copy / "weights.safetensors", tensors)
    _re_sign(copy)
    assert _install(copy, tmp_path / "reg1", demo_env).decision == "rejected"  # нет верификатора
    copy2 = tmp_path / "poisoned_any2"
    shutil.copytree(copy, copy2)
    report = install_package(copy2, tmp_path / "reg2", allow_unverified=True)
    assert report.decision == "admitted_provisional"  # допускается только provisional + аудит
