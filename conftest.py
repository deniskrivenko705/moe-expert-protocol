"""Общие фикстуры: demo-данные, хост и экспертный пакет собираются один раз
на сессию тестов (детерминированно, seed=13/101)."""

from __future__ import annotations

import pytest


@pytest.fixture(scope="session")
def demo_env(tmp_path_factory):
    from uea.bench.demo_expert import build_demo_expert_package
    from uea.bench.synthetic_host import build_host
    from uea.bench.tasks import build_data, build_vocab

    base = tmp_path_factory.mktemp("demo")
    data = build_data(13)
    host = build_host(data, build_vocab(), seed=101)
    host.save(base / "host.npz")
    pkg = build_demo_expert_package(
        data, host, base / "expert", base_checkpoint_hash=host.checkpoint_sha256()
    )
    return {"base": base, "data": data, "host": host, "package": pkg}
