"""Роутер: token-mask и cosine режимы, budget, fallback, batch-API."""

from __future__ import annotations

import numpy as np
import pytest

from uea.routing.router import (
    BatchRouteDecisions,
    ExpertRouteEntry,
    LightweightRouter,
    RouteDecision,
)


def _cosine_entries():
    rng = np.random.default_rng(7)
    cd1 = rng.normal(size=16)
    cg1 = rng.normal(size=16)
    cd2 = rng.normal(size=16)
    return [
        ExpertRouteEntry("exp-a", cd1, cg1, alpha=10.0, threshold=0.0),
        ExpertRouteEntry("exp-b", cd2, cg1, alpha=10.0, threshold=0.0),
    ]


def test_token_mask_mode_routes_domain_only():
    mask = np.zeros(512)
    mask[:320] = 1.0
    mask[480:496] = 1.0
    router = LightweightRouter(
        [ExpertRouteEntry("exp-a", np.ones(4), np.ones(4), 12.0, 0.5, domain_token_mask=mask)],
        confidence_threshold=0.6,
    )
    domain_rows = [[0, 5, 100, 490], [319, 480]]
    general_rows = [[320, 400, 496], [500]]
    batch = router.route_batch(domain_rows + general_rows)
    assert isinstance(batch, BatchRouteDecisions)
    assert batch.routed_mask.tolist() == [True, True, False, False]
    assert batch.confidence[:2].min() > 0.9
    assert batch.confidence[2:].max() < 0.1
    decision = batch[0]
    assert isinstance(decision, RouteDecision)
    assert decision.expert_id == "exp-a" and not decision.fallback
    assert batch[2].fallback and batch[2].expert_id is None


def test_token_mask_partial_share():
    mask = np.zeros(512)
    mask[:320] = 1.0
    router = LightweightRouter(
        [ExpertRouteEntry("exp-a", np.ones(4), np.ones(4), 12.0, 0.5, domain_token_mask=mask)],
        confidence_threshold=0.6,
    )
    # доля доменных токенов 0.5 → p = sigmoid(0) = 0.5 < 0.6 → fallback
    batch = router.route_batch([[0, 1, 400, 401]])
    assert not batch.routed_mask[0]
    # доля 0.75 → p ≈ sigmoid(3) ≈ 0.95 → routed
    batch2 = router.route_batch([[0, 1, 2, 400]])
    assert batch2.routed_mask[0]


def test_cosine_mode_nearest_centroid():
    entries = _cosine_entries()
    router = LightweightRouter(entries, confidence_threshold=0.5, budget=1)
    f_near_a = entries[0].centroid_domain * 5.0
    batch = router.route_batch(features=np.asarray([f_near_a]))
    assert batch.routed_mask[0]
    assert batch[0].expert_id == "exp-a"
    f_near_b = entries[1].centroid_domain * 5.0
    batch2 = router.route_batch(features=np.asarray([f_near_b]))
    assert batch2[0].expert_id == "exp-b"


def test_budget_limits_experts_per_request():
    rng = np.random.default_rng(3)
    entries = []
    for k in range(4):
        entries.append(ExpertRouteEntry(f"exp-{k}", rng.normal(size=16), rng.normal(size=16), 20.0, 0.0))
    router = LightweightRouter(entries, confidence_threshold=0.2, budget=2)
    batch = router.route_batch(features=rng.normal(size=(5, 16)))
    for i in range(5):
        w = batch.weights_of(i)
        assert len(w) <= 2
        if len(w) > 1:
            assert abs(sum(w.values()) - 1.0) < 1e-9


def test_high_confidence_threshold_forces_fallback():
    entries = _cosine_entries()
    router = LightweightRouter(entries, confidence_threshold=0.999999, budget=1)
    batch = router.route_batch(features=np.asarray([entries[0].centroid_domain * 5.0]))
    assert not batch.routed_mask[0]
    assert batch[0].expert_id is None


def test_empty_registry_falls_back():
    router = LightweightRouter([], confidence_threshold=0.6)
    batch = router.route_batch([[1, 2, 3]])
    assert len(batch) == 1 and not batch.routed_mask[0]


def test_missing_inputs_raise():
    router = LightweightRouter(_cosine_entries())
    with pytest.raises(Exception):
        router.route_batch()


def test_determinism():
    entries = _cosine_entries()
    router = LightweightRouter(entries, confidence_threshold=0.5)
    feats = np.random.default_rng(11).normal(size=(8, 16))
    c1 = router.route_batch(features=feats)
    c2 = router.route_batch(features=feats)
    assert np.array_equal(c1.routed_mask, c2.routed_mask)
    assert np.allclose(c1.confidence, c2.confidence)


def test_route_single_matches_batch():
    mask = np.zeros(512)
    mask[:320] = 1.0
    router = LightweightRouter(
        [ExpertRouteEntry("exp-a", np.ones(4), np.ones(4), 12.0, 0.5, domain_token_mask=mask)],
        confidence_threshold=0.6,
    )
    toks = [0, 1, 2, 490]
    single = router.route_single([toks])
    assert single.routed
    assert router.route_batch([toks])[0].expert_id == single.expert_id
