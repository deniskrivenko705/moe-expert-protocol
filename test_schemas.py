"""JSON Schema: валидные примеры проходят, битые — нет."""

from __future__ import annotations

import json

from uea.core.manifest import schema_errors


def _load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_demo_manifest_passes_schema(demo_env):
    manifest = _load(demo_env["package"] / "manifest.json")
    assert schema_errors(manifest, "manifest") == []


def test_demo_passport_passes_schema(demo_env):
    passport = _load(demo_env["package"] / "behavioral_passport.json")
    assert schema_errors(passport, "behavioral_passport") == []


def test_manifest_wrong_format():
    manifest = {
        "format": "moe-expert/2",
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
    assert any("format" in e for e in errs)


def test_manifest_missing_required():
    errs = schema_errors({"format": "moe-expert/1"}, "manifest")
    assert any("required" in e for e in errs)


def test_manifest_bad_hash_pattern():
    manifest = {
        "format": "moe-expert/1",
        "expert_id": "abc",
        "expert_type": "lora",
        "base_family": "qwen",
        "base_checkpoint_hash": "md5:deadbeef",
        "hidden_size": 1,
        "intermediate_size": 1,
        "tokenizer_hash": "sha256:" + "0" * 64,
        "routing_schema": {"routed_count": 1, "top_k": 1},
        "slot_mapping": {},
        "license": "MIT",
        "checksum": "sha256:" + "0" * 64,
    }
    errs = schema_errors(manifest, "manifest")
    assert any("base_checkpoint_hash" in e for e in errs)


def test_manifest_bad_expert_type():
    manifest = {
        "format": "moe-expert/1",
        "expert_id": "abc",
        "expert_type": "magic",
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
    assert any("expert_type" in e for e in schema_errors(manifest, "manifest"))


def test_passport_missing_suites():
    passport = {"expert_id": "abc"}
    errs = schema_errors(passport, "behavioral_passport")
    assert any("required" in e for e in errs)


def test_passport_bad_routing_accuracy():
    passport = _demo_passport()
    passport["routing"]["accuracy"] = 1.5
    assert any("routing.accuracy" in e or "accuracy" in e for e in schema_errors(passport, "behavioral_passport"))


def _demo_passport():
    return {
        "expert_id": "abc",
        "verifier": {"name": "v", "version": "1"},
        "suites": {
            "domain": {"n_examples": 10, "metrics": {"accuracy": 0.9}},
            "general": {"n_examples": 10, "metrics": {"accuracy": 0.8, "degradation_pp": 0.0}},
        },
        "routing": {"accuracy": 0.9, "fallback_rate": 0.1},
        "performance": {"latency_overhead_pct": 1.0, "token_overhead_pct": 0.0},
        "limits": {"domains": ["x"], "known_failures": []},
        "created_at": "2026-01-01T00:00:00+00:00",
    }


def test_passport_valid_example():
    assert schema_errors(_demo_passport(), "behavioral_passport") == []


def test_telemetry_event_schema():
    from uea.telemetry.events import make_event

    event = make_event("t", 0, "e", 0.9, 1, 1.0, fallback=False, checksum="sha256:" + "a" * 64)
    assert schema_errors(event, "telemetry_event") == []
    event["stage"] = "invalid_stage"
    assert schema_errors(event, "telemetry_event")
    del event["fallback"]
    assert schema_errors(event, "telemetry_event")
