"""Адаптерный слой: token aligner, tensor projector, slot mapper."""

from __future__ import annotations

import json

import numpy as np
import pytest

from uea.adapter.slot_mapper import resolve_slots
from uea.adapter.tensor_projector import procrustes, project_lora
from uea.adapter.token_aligner import TokenAligner


# ----------------------------- TokenAligner --------------------------- #
SRC = ["Hello", "World", "Finance", "Risk", "<unk>"]
DST = ["hello", "world", "finance", "risk", "extra", "tokens"]


def test_aligner_build_and_coverage():
    a = TokenAligner.build(SRC, DST, unk_dst_id=0)
    assert a.mapping == {0: 0, 1: 1, 2: 2, 3: 3}
    assert a.coverage == pytest.approx(4 / 5)
    assert a.align_ids([0, 1, 2]) == [0, 1, 2]


def test_aligner_unk_fallback():
    a = TokenAligner.build(SRC, ["hello"], unk_dst_id=0)
    assert a.align_ids([1, 2, 3]) == [0, 0, 0]
    assert a.coverage == pytest.approx(1 / 5)


def test_aligner_no_duplicate_targets():
    a = TokenAligner.build(["a", "A"], ["a"], unk_dst_id=0)
    assert list(a.mapping.values()) == [0]


def test_aligner_save_load_roundtrip(tmp_path):
    a = TokenAligner.build(SRC, DST, unk_dst_id=5)
    p = a.save(tmp_path / "alignments" / "token_map.json")
    b = TokenAligner.load(p)
    assert b.mapping == a.mapping and b.unk_dst_id == 5
    data = json.loads(p.read_text(encoding="utf-8"))
    assert data["coverage"] == pytest.approx(a.coverage)


# --------------------------- TensorProjector --------------------------- #
def test_procrustes_recovers_rotation():
    rng = np.random.default_rng(5)
    X = rng.normal(size=(50, 8))
    Q = np.linalg.qr(rng.normal(size=(8, 8)))[0]
    Y = X @ Q
    R = procrustes(X, Y)
    np.testing.assert_allclose(R @ R.T, np.eye(8), atol=1e-10)
    err = np.linalg.norm(X @ R - Y)
    assert err < 1e-8


def test_procrustes_identity_on_same_space():
    rng = np.random.default_rng(6)
    X = rng.normal(size=(30, 6))
    R = procrustes(X, X)
    np.testing.assert_allclose(R, np.eye(6), atol=1e-10)


def test_project_lora_input_space():
    rng = np.random.default_rng(7)
    A = rng.normal(size=(4, 16))
    B = rng.normal(size=(8, 4))
    R = np.linalg.qr(rng.normal(size=(16, 16)))[0]
    A2, B2 = project_lora(A, B, R_in=R)
    np.testing.assert_allclose(B2 @ A2, B @ A @ R, atol=1e-10)


def test_project_lora_output_space():
    rng = np.random.default_rng(8)
    A = rng.normal(size=(4, 16))
    B = rng.normal(size=(8, 4))
    R = np.linalg.qr(rng.normal(size=(8, 8)))[0]
    A2, B2 = project_lora(A, B, R_out=R)
    np.testing.assert_allclose(B2 @ A2, R @ B @ A, atol=1e-10)


def test_project_lora_shape_mismatch_raises():
    A = np.zeros((2, 8))
    B = np.zeros((4, 2))
    with pytest.raises(ValueError):
        project_lora(A, B, R_in=np.eye(9))
    with pytest.raises(ValueError):
        project_lora(A, B, R_out=np.eye(5))


# ----------------------------- SlotMapper ------------------------------ #
HOST_MODULES = [
    "host.layers.0.mlp.gate",
    "host.layers.1.mlp.gate",
    "host.layers.0.self_attn.q_proj",
    "head.classifier",
]


def test_slot_mapper_wildcard():
    resolved = resolve_slots(["host.layers.*.mlp.gate"], HOST_MODULES)
    assert resolved["host.layers.*.mlp.gate"] == ["host.layers.0.mlp.gate", "host.layers.1.mlp.gate"]


def test_slot_mapper_exact():
    resolved = resolve_slots(["head.classifier"], HOST_MODULES)
    assert resolved["head.classifier"] == ["head.classifier"]


def test_slot_mapper_missing_pattern_raises():
    with pytest.raises(KeyError):
        resolve_slots(["host.layers.*.mlp.nope"], HOST_MODULES)


# ------------------- Procrustes на РАЗНЫХ размерностях ----------------- #
# Ревизия MVP, п. 7: «тесты same-dim». Теперь перенос между пространствами
# с разным hidden_size покрыт тестами (база cross-family Phase 2).

from uea.adapter.tensor_projector import procrustes_rectangular  # noqa: E402


def test_procrustes_rectangular_wider_target():
    """d_x=16 → d_y=24: R с ортонормированными строками восстанавливается точно."""
    rng = np.random.default_rng(9)
    X = rng.normal(size=(40, 16))
    G = rng.normal(size=(16, 24))
    R_true = np.linalg.qr(G.T)[0].T          # (16, 24), строки ортонормированы
    Y = X @ R_true
    R = procrustes_rectangular(X, Y)
    assert R.shape == (16, 24)
    np.testing.assert_allclose(R @ R.T, np.eye(16), atol=1e-10)
    assert np.linalg.norm(X @ R - Y) < 1e-8


def test_procrustes_rectangular_narrower_target():
    """d_x=24 → d_y=16: точное восстановление возможно, когда цель лежит
    в топ-собственном подпространстве X (реальный случай выравнивания
    главных подпространств двух хостов); R имеет ортонормированные столбцы."""
    rng = np.random.default_rng(10)
    X = rng.normal(size=(40, 24))
    C = X.T @ X
    P = np.linalg.eigh(C)[1]                       # по возрастанию λ
    P_top = P[:, ::-1][:, :16]                     # топ-16 (по убыванию λ)
    V0 = np.linalg.qr(rng.normal(size=(16, 16)))[0]
    R_true = P_top @ V0                            # (24, 16), столбцы ортонормированы
    Y = X @ R_true
    R = procrustes_rectangular(X, Y)
    assert R.shape == (24, 16)
    np.testing.assert_allclose(R.T @ R, np.eye(16), atol=1e-10)
    assert np.linalg.norm(X @ R - Y) < 1e-8


def test_project_lora_cross_dim_input_space():
    """LoRA-факторы переносятся в пространство другой размерности:
    ΔW' = B·(A·R_in) точно соответствует B·A на выровненных якорях."""
    rng = np.random.default_rng(11)
    A = rng.normal(size=(4, 16))
    B = rng.normal(size=(8, 4))
    R = np.linalg.qr(rng.normal(size=(24, 16)))[0].T   # (16, 24)
    A2, B2 = project_lora(A, B, R_in=R)
    assert A2.shape == (4, 24) and B2.shape == (8, 4)
    np.testing.assert_allclose(B2 @ A2, B @ A @ R, atol=1e-10)


def test_project_lora_cross_dim_validation():
    A = np.zeros((2, 8))
    B = np.zeros((4, 2))
    with pytest.raises(ValueError):
        project_lora(A, B, R_in=np.eye(9))            # не согласован по d_in
    with pytest.raises(ValueError):
        project_lora(A, B, R_in=np.eye(16))           # d_in=16, а у A d_in=8
