"""CLI: команды validate/install/route/bench/telemetry/demo."""

from __future__ import annotations

import json

import pytest

from uea.cli import main


def test_cli_validate_ok(demo_env):
    assert main(["validate", "--package", str(demo_env["package"])]) == 0


def test_cli_validate_fail(tmp_path, demo_env):
    import shutil

    copy = tmp_path / "broken"
    shutil.copytree(demo_env["package"], copy)
    (copy / "LICENSE").write_text("mutated", encoding="utf-8")
    assert main(["validate", "--package", str(copy)]) == 1


def test_cli_install_and_route(demo_env, tmp_path):
    registry = tmp_path / "registry"
    rc = main([
        "install", "--package", str(demo_env["package"]),
        "--registry", str(registry),
        "--host-npz", str(demo_env["base"] / "host.npz"),
    ])
    assert rc == 0
    index = json.loads((registry / "index.json").read_text(encoding="utf-8"))
    expert_path = index["experts"][0]["path"]

    rc = main([
        "route", "--package", expert_path,
        "--host-npz", str(demo_env["base"] / "host.npz"),
        "--tokens", "0 1 2 490",
    ])
    assert rc == 0


def test_cli_bench_json(demo_env, tmp_path, capsys):
    out = tmp_path / "bench"
    rc = main([
        "bench", "--package", str(demo_env["package"]),
        "--host-npz", str(demo_env["base"] / "host.npz"),
        "--out", str(out), "--seed", "13", "--json",
    ])
    assert rc == 0
    report = json.loads(capsys.readouterr().out)
    assert report["acceptance_all_pass"] is True
    assert (out / "report.json").is_file()
    assert (out / "telemetry.jsonl").is_file()

    rc = main(["telemetry", "--events", str(out / "telemetry.jsonl")])
    assert rc == 0


def test_cli_full_demo(tmp_path):
    workdir = tmp_path / "demo_run"
    rc = main(["demo", "--workdir", str(workdir), "--seed", "13"])
    assert rc == 0
    assert (workdir / "report.json").is_file()
    assert (workdir / "telemetry.jsonl").is_file()
    assert (workdir / "registry" / "index.json").is_file()
    assert (workdir / "registry" / "audit.jsonl").is_file()
