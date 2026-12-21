"""Ревизия 2 (P0/P1): классы совместимости, анти-Goodhart гейты,
accounting-слой и каскадный режим."""

from __future__ import annotations

import json
import shutil

import numpy as np
import pytest

from uea.bench.acceptance import evaluate_acceptance
from uea.core import checksums as cs
from uea.core.installer import SyntheticVerifierBackend, install_package
from uea.core.manifest import schema_errors
from uea.core.validator import validate_package


# --------------------------------------------------------------------- #
# Схемы: compatibility_class и general_safety
# --------------------------------------------------------------------- #

def _demo_manifest(env):
    return json.loads((env["package"] / "manifest.json").read_text(encoding="utf-8"))


def _demo_passport(env):
    return json.loads((env["package"] / "behavioral_passport.json").read_text(encoding="utf-8"))


def test_demo_manifest_has_compatibility_class(demo_env):
    manifest = _demo_manifest(demo_env)
    assert manifest["compatibility_class"] == "A"
    assert schema_errors(manifest, "manifest") == []


def test_manifest_without_compatibility_class_rejected():
    manifest = {
        "format": "moe-expert/1",
        "expert_id": "abc",
        "expert_type": "lora",
        "base_family": "qwen",
        "base_checkpoint_hash": "sha256:" + "0" * 64,
        "hidden_size": 1,
        "intermediate_size": 1,
        "tokenizer_hash": "sha256:" + "0" * 64,
        "routing_schema": {"routed_count": 1, "top_k": 1},
        "slot_mapping": {},
        "license": "MIT",
        "checksum": "sha256:" + "0" * 64,
    }
    errs = schema_errors(manifest, "manifest")
    assert any("compatibility_class" in e for e in errs)
    bad = dict(manifest, compatibility_class="D")
    assert any("compatibility_class" in e for e in schema_errors(bad, "manifest"))


def test_passport_general_safety_schema(demo_env):
    passport = _demo_passport(demo_env)
    gs = passport["general_safety"]
    assert gs["evidence"] == "adversarial"
    assert gs["n_general_routed"] == 0
    assert passport["suites"]["general"]["metrics"]["degradation_pp"] is None
    assert schema_errors(passport, "behavioral_passport") == []

    bad = dict(passport, general_safety=dict(gs, evidence="magic"))
    assert any("general_safety" in e for e in schema_errors(bad, "behavioral_passport"))


# --------------------------------------------------------------------- #
# Установщик: гейты класса совместимости и пустой метрики
# --------------------------------------------------------------------- #

def _repacked_copy(env, tmp_path, name="copy", patch_manifest=None, patch_passport=None):
    copy = tmp_path / name
    shutil.copytree(env["package"], copy)
    if patch_manifest:
        m = json.loads((copy / "manifest.json").read_text(encoding="utf-8"))
        m.update(patch_manifest)
        (copy / "manifest.json").write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")
    if patch_passport:
        p = json.loads((copy / "behavioral_passport.json").read_text(encoding="utf-8"))
        p.update(patch_passport)
        (copy / "behavioral_passport.json").write_text(json.dumps(p, ensure_ascii=False, indent=2), encoding="utf-8")
    cs.write_checksums(copy)
    return copy


def test_install_rejects_class_c(demo_env, tmp_path):
    copy = _repacked_copy(demo_env, tmp_path, patch_manifest={"compatibility_class": "C"})
    report = install_package(copy, tmp_path / "reg",
                             backend=SyntheticVerifierBackend(demo_env["host"]), host=demo_env["host"])
    assert report.decision == "rejected"
    assert any("compatibility_class=C" in s.detail for s in report.steps)


def test_install_rejects_class_b_without_evidence(demo_env, tmp_path):
    copy = _repacked_copy(demo_env, tmp_path, patch_manifest={"compatibility_class": "B"})
    report = install_package(copy, tmp_path / "reg",
                             backend=SyntheticVerifierBackend(demo_env["host"]), host=demo_env["host"])
    assert report.decision == "rejected"
    assert any("compatibility_class=B" in s.detail for s in report.steps)


def test_install_rejects_empty_metric_passport(demo_env, tmp_path):
    # Деградация «0.0» при n_general_routed=0 — «пустая метрика», отказ.
    copy = _repacked_copy(demo_env, tmp_path, patch_passport={
        "general_safety": {"evidence": "none", "n_general_routed": 0},
    })
    p = json.loads((copy / "behavioral_passport.json").read_text(encoding="utf-8"))
    p["suites"]["general"]["metrics"]["degradation_pp"] = 0.0
    (copy / "behavioral_passport.json").write_text(json.dumps(p, ensure_ascii=False, indent=2), encoding="utf-8")
    cs.write_checksums(copy)

    result = validate_package(copy)
    assert not result.ok
    assert any("пустая метрика" in e for e in result.errors)

    report = install_package(copy, tmp_path / "reg",
                             backend=SyntheticVerifierBackend(demo_env["host"]), host=demo_env["host"])
    assert report.decision == "rejected"
    assert any("пустая метрика" in s.detail for s in report.steps)


def test_install_admits_demo_with_adversarial_evidence(demo_env, tmp_path):
    report = install_package(demo_env["package"], tmp_path / "reg",
                             backend=SyntheticVerifierBackend(demo_env["host"]), host=demo_env["host"],
                             host_tokenizer_hash=demo_env["host"].tokenizer_hash)
    assert report.ok
    assert report.metrics["general_degradation_pp"] is None
    assert report.metrics["general_rows_routed"] == 0


# --------------------------------------------------------------------- #
# AccountingMiddleware: учёт как слой рантайма
# --------------------------------------------------------------------- #

def test_accounting_middleware_counts_match_manual(demo_env):
    from uea.routing.accounting import AccountingMiddleware
    from uea.routing.runtime import ExpertRuntime
    from uea.routing.token_accounting import TokenAccounting

    host, data = demo_env["host"], demo_env["data"]
    runtime = ExpertRuntime.from_package(demo_env["package"], host)
    rows = data.domain_test[:10]

    mw = AccountingMiddleware(runtime)
    preds, decisions, _ = mw.predict_batch(
        [r.tokens for r in rows], task_prefix="t",
        success_fn=lambda p, i: int(p[i]) == int(rows[i].intent),
    )
    manual = TokenAccounting()
    for i, r in enumerate(rows):
        manual.add_request(len(r.tokens), 1, 0, bool(decisions[i].routed),
                           bool(int(preds[i]) == r.intent))
    assert mw.accounting.summary() == manual.summary()
    assert mw.requests == 10
    s = mw.summary()
    assert s["success_rate"] > 0.9  # эксперт на доменных примерах почти всегда прав


def test_accounting_weighted_cost(demo_env):
    from uea.routing.accounting import AccountingMiddleware
    from uea.routing.runtime import ExpertRuntime

    runtime = ExpertRuntime.from_package(demo_env["package"], demo_env["host"])
    mw = AccountingMiddleware(runtime, strong_cost_per_token=3.0)
    mw.predict_batch([r.tokens for r in demo_env["data"].domain_test[:5]])
    s = mw.summary()
    assert s["strong_cost_per_token"] == 3.0
    assert s["weighted_cost_per_successful_task"] == pytest.approx(
        3.0 * s["cost_units_per_successful_task"], rel=1e-3
    )


# --------------------------------------------------------------------- #
# Каскад: бюджет эскалации и стоимость
# --------------------------------------------------------------------- #

@pytest.fixture(scope="module")
def cascade_env(demo_env):
    from uea.bench.synthetic_host import build_host
    from uea.bench.tasks import build_vocab

    strong = build_host(demo_env["data"], build_vocab(), seed=777,
                        dim=512, hidden=3072, ridge=0.5,
                        domain_subsample=600, domain_weight=1.0, mask_domain=False)
    return demo_env, strong


def test_cascade_escalation_respects_budget(cascade_env):
    from uea.routing.cascade import CascadeConfig, CascadeRuntime
    from uea.routing.runtime import ExpertRuntime

    env, strong = cascade_env
    runtime = ExpertRuntime.from_package(env["package"], env["host"])
    cfg = CascadeConfig(host_margin_floor=0.9, max_escalation_rate=0.25)
    cascade = CascadeRuntime(runtime, strong, cfg)
    rows = env["data"].general_test[:128]
    preds, decisions, logits, want = cascade.predict_batch([r.tokens for r in rows])
    assert want.mean() <= cfg.max_escalation_rate + 1e-9
    assert cascade.summary()["escalated"] == int(want.sum())
    assert len(preds) == len(rows)


def test_cascade_improves_or_matches_single(cascade_env):
    from uea.routing.cascade import CascadeConfig, CascadeRuntime, run_cascade_evaluation
    from uea.routing.runtime import ExpertRuntime

    env, strong = cascade_env
    data = env["data"]
    report = run_cascade_evaluation(env["host"], strong, env["package"], data)
    # бюджет эскалации соблюдён
    assert report["escalation"]["escalation_rate"] <= report["meta"]["max_escalation_rate"] + 1e-9
    # каскад не хуже single на общем потоке (сильный хост закрывает неуверенные)
    assert report["accuracy"]["all"]["cascade"] >= report["accuracy"]["all"]["single"]
    # стоимость каскада выше single, но ниже только сильного хоста
    cost = report["cost_per_successful_task"]
    assert cost["cascade"] >= cost["cheap_single"]
    assert cost["cascade"] < cost["strong_only"]


def test_cascade_runtime_is_deterministic(cascade_env):
    from uea.routing.cascade import CascadeConfig, CascadeRuntime
    from uea.routing.runtime import ExpertRuntime

    env, strong = cascade_env
    runtime = ExpertRuntime.from_package(env["package"], env["host"])
    rows = [r.tokens for r in env["data"].general_test[:64]]
    c1 = CascadeRuntime(runtime, strong, CascadeConfig(host_margin_floor=0.6))
    p1, _, _, m1 = c1.predict_batch(list(rows))
    c2 = CascadeRuntime(runtime, strong, CascadeConfig(host_margin_floor=0.6))
    p2, _, _, m2 = c2.predict_batch(list(rows))
    assert np.array_equal(p1, p2) and np.array_equal(m1, m2)
