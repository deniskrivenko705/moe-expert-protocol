"""CLI UEA: make-demo-expert, pack, validate, install, route, bench,
telemetry, demo. Все команды поддерживают ``--json`` для машиночитаемого
вывода; коды возврата соответствуют успеху/провалу приёмки.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _print(data) -> None:
    print(json.dumps(data, ensure_ascii=False, indent=2))


def _load_host(path: str):
    from uea.bench.synthetic_host import SyntheticHost

    return SyntheticHost.load(path)


def cmd_make_demo_expert(ns) -> int:
    from uea.bench.demo_expert import build_demo_expert_package
    from uea.bench.synthetic_host import build_host
    from uea.bench.tasks import build_data, build_vocab

    data = build_data(ns.seed)
    vocab = build_vocab()
    host = build_host(data, vocab, seed=ns.seed + 88)
    host.save(ns.host_npz)
    out = build_demo_expert_package(data, host, ns.out, base_checkpoint_hash=host.checkpoint_sha256())
    _print({"package": str(out), "expert_id": "synthetic-finance-intents-v1", "host_npz": str(ns.host_npz)})
    return 0


def cmd_validate(ns) -> int:
    from uea.core.validator import validate_package

    result = validate_package(ns.package)
    _print(result.to_dict())
    return 0 if result.ok else 1


def cmd_install(ns) -> int:
    from uea.core.installer import SyntheticVerifierBackend, install_package

    host = _load_host(ns.host_npz) if ns.host_npz else None
    backend = SyntheticVerifierBackend(host) if host is not None else None
    report = install_package(
        ns.package,
        ns.registry,
        backend=backend,
        host=host,
        host_tokenizer_hash=host.tokenizer_hash if host is not None else None,
        allow_unverified=ns.allow_unverified,
    )
    _print(report.to_dict())
    return 0 if report.ok else 1


def cmd_route(ns) -> int:
    from uea.routing.runtime import ExpertRuntime

    host = _load_host(ns.host_npz)
    runtime = ExpertRuntime.from_package(ns.package, host, confidence_threshold=ns.confidence, budget=ns.budget)
    tokens = [int(x) for x in str(ns.tokens).replace(",", " ").split()]
    preds, decisions, _ = runtime.predict_batch([tokens], budget=ns.budget)
    d = decisions[0]
    _print({
        "tokens": tokens,
        "expert_id": d.expert_id if d.routed else None,
        "routed": d.routed,
        "fallback": d.fallback,
        "confidence": round(float(d.confidence), 6),
        "score": round(float(d.score), 6),
        "prediction": int(preds[0]),
        "intent_name": host.intent_names[int(preds[0])] if int(preds[0]) < len(host.intent_names) else str(preds[0]),
    })
    return 0


def cmd_bench(ns) -> int:
    from uea.bench.benchmark import run_benchmark
    from uea.bench.tasks import build_data

    host = _load_host(ns.host_npz)
    data = build_data(ns.seed)
    out_dir = Path(ns.out) if ns.out else None
    report = run_benchmark(
        host, ns.package, data, seed=ns.seed, out_dir=out_dir,
        confidence_threshold=ns.confidence, budget=ns.budget,
    )
    if ns.json:
        _print(report)
    else:
        _print_human_report(report)
    return 0 if report["acceptance_all_pass"] else 1


def cmd_telemetry(ns) -> int:
    from uea.telemetry.report import aggregate

    _print(aggregate(ns.events))
    return 0


def cmd_demo(ns) -> int:
    from uea.bench.benchmark import run_benchmark
    from uea.bench.demo_expert import build_demo_expert_package
    from uea.bench.synthetic_host import build_host
    from uea.bench.tasks import build_data, build_vocab
    from uea.core.installer import SyntheticVerifierBackend, install_package
    from uea.core.validator import validate_package
    from uea.telemetry.error_graph import ErrorGraph
    from uea.telemetry.events import read_events
    from uea.telemetry.report import aggregate

    workdir = Path(ns.workdir)
    workdir.mkdir(parents=True, exist_ok=True)

    data = build_data(ns.seed)
    vocab = build_vocab()
    host = build_host(data, vocab, seed=ns.seed + 88)
    host.save(workdir / "host.npz")

    pkg = build_demo_expert_package(data, host, workdir / "expert", base_checkpoint_hash=host.checkpoint_sha256())
    out = {"package": str(pkg)}

    validation = validate_package(pkg)
    out["validation"] = validation.to_dict()
    if not validation.ok:
        _print(out)
        return 1

    install = install_package(
        pkg, workdir / "registry",
        backend=SyntheticVerifierBackend(host), host=host,
        host_tokenizer_hash=host.tokenizer_hash,
    )
    out["install"] = install.to_dict()
    if not install.ok:
        _print(out)
        return 1

    report = run_benchmark(
        host, Path(install.package_path), data, seed=ns.seed, out_dir=workdir,
        confidence_threshold=ns.confidence, budget=ns.budget,
    )
    out["benchmark"] = report
    out["telemetry"] = aggregate(workdir / "telemetry.jsonl")
    events, _bad = read_events(workdir / "telemetry.jsonl")
    out["error_graph"] = ErrorGraph.from_events(events).summary()

    if ns.mode == "cascade":
        from uea.routing.cascade import run_cascade_evaluation

        strong = build_host(
            data, vocab, seed=ns.seed + 777, dim=512, hidden=3072, ridge=0.5,
            domain_subsample=600, domain_weight=1.0, mask_domain=False,
        )
        cascade_report = run_cascade_evaluation(
            host, strong, Path(install.package_path), data, seed=ns.seed,
            confidence_threshold=ns.confidence, budget=ns.budget,
        )
        (workdir / "report_cascade.json").write_text(
            json.dumps(cascade_report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        out["cascade"] = cascade_report

    if ns.json:
        _print(out)
    else:
        _print_human_report(report)
        print("\nТелеметрия:", json.dumps(out["telemetry"], ensure_ascii=False))
        print("Граф ошибок:", json.dumps(out["error_graph"], ensure_ascii=False))
        if "cascade" in out:
            _print_cascade_report(out["cascade"])
    return 0 if report["acceptance_all_pass"] else 1


def _print_cascade_report(c: dict) -> None:
    a = c["accuracy"]
    print("\nКаскад (P1): дешёвый хост+эксперт → эскалация сильному")
    print(f"  Эскалация: all {c['escalation']['escalation_rate']*100:5.1f}% "
          f"(бюджет {c['escalation']['max_escalation_rate']*100:.0f}%) | "
          f"домен {a['domain']['escalation_rate']*100:.1f}% | "
          f"общие {a['general']['escalation_rate']*100:.1f}%")
    print(f"  Точность all: single {a['all']['single']*100:5.1f}% → cascade {a['all']['cascade']*100:5.1f}% "
          f"(strong-only {a['all']['strong_only']*100:.1f}%)")
    cost = c["cost_per_successful_task"]
    print(f"  Стоимость успешной задачи: single {cost['cheap_single']:.1f} | "
          f"cascade {cost['cascade']:.1f} | strong-only {cost['strong_only']:.1f} "
          f"(токен-экв. дешёвого хоста, strong={c['meta']['strong_cost_per_token']:.0f}x)")


def _print_human_report(report: dict) -> None:
    q = report["quality"]
    print(f"Эксперт: {report['meta']['expert_id']} (seed={report['meta']['seed']})")
    print(f"Домен:    хост {q['domain_accuracy_host']*100:5.1f}%  →  хост+эксперт {q['domain_accuracy_system']*100:5.1f}%  "
          f"(прирост {q['domain_gain_pp']:+.1f} п.п.)")
    print(f"Общие:    хост {q['general_accuracy_host']*100:5.1f}%  →  хост+эксперт {q['general_accuracy_system']*100:5.1f}%  "
          f"(деградация {q['general_degradation_pp']:+.2f} п.п.)")
    print(f"Роутинг:  точность {q['routing_accuracy']*100:.1f}%  |  fallback на общих {q['fallback_rate_general']*100:.1f}%")
    print(f"Оверхед:  токены {q['token_overhead_pct']:.2f}%  |  latency {report['latency']['overhead_pct']:+.2f}%")
    c = report["cost"]
    print(f"Стоимость успешной задачи: {c['host_cost_per_successful_task']:.1f} → {c['system_cost_per_successful_task']:.1f} "
          f"ток. ({c['reduction_pct']:+.1f}%)")
    print("Приёмка (MVP):")
    for entry in report["acceptance"]:
        mark = "PASS" if entry["pass"] else "FAIL"
        print(f"  [{mark}] {entry['criterion']}: {entry['actual']} {entry['target']}")
    print(f"Итог: {'ВСЕ КРИТЕРИИ ВЫПОЛНЕНЫ' if report['acceptance_all_pass'] else 'ЕСТЬ ПРОВАЛЫ КРИТЕРИЕВ'}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="uea", description="UEA — Universal Expert Adapter (moe-expert/1)")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("make-demo-expert", help="собрать demo-экспертный пакет moe-expert/1")
    sp.add_argument("--out", required=True)
    sp.add_argument("--host-npz", required=True)
    sp.add_argument("--seed", type=int, default=13)
    sp.set_defaults(func=cmd_make_demo_expert)

    sp = sub.add_parser("validate", help="валидатор пакета (структура, схемы, checksums, лицензия)")
    sp.add_argument("--package", required=True)
    sp.set_defaults(func=cmd_validate)

    sp = sub.add_parser("install", help="установочный протокол с поведенческим тестом и аудитом")
    sp.add_argument("--package", required=True)
    sp.add_argument("--registry", required=True)
    sp.add_argument("--host-npz", default=None, help="npz хоста для синтетического верификатора")
    sp.add_argument("--allow-unverified", action="store_true", help="provisional-допуск без верификатора (аудируется)")
    sp.set_defaults(func=cmd_install)

    sp = sub.add_parser("route", help="маршрутизация примера через реестр/пакет")
    sp.add_argument("--package", required=True)
    sp.add_argument("--host-npz", required=True)
    sp.add_argument("--tokens", required=True, help="id токенов через пробел/запятую")
    sp.add_argument("--budget", type=int, default=1)
    sp.add_argument("--confidence", type=float, default=0.6)
    sp.set_defaults(func=cmd_route)

    sp = sub.add_parser("bench", help="бенчмарк «хост vs хост + эксперт»")
    sp.add_argument("--package", required=True)
    sp.add_argument("--host-npz", required=True)
    sp.add_argument("--out", default=None, help="каталог для report.json/telemetry.jsonl")
    sp.add_argument("--seed", type=int, default=13)
    sp.add_argument("--budget", type=int, default=1)
    sp.add_argument("--confidence", type=float, default=0.6)
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmd_bench)

    sp = sub.add_parser("telemetry", help="агрегированный отчёт по событиям телеметрии")
    sp.add_argument("--events", required=True)
    sp.set_defaults(func=cmd_telemetry)

    sp = sub.add_parser("demo", help="полный цикл: сборка → валидация → установка → бенчмарк → отчёт")
    sp.add_argument("--workdir", default="uea_demo_run")
    sp.add_argument("--seed", type=int, default=13)
    sp.add_argument("--budget", type=int, default=1)
    sp.add_argument("--confidence", type=float, default=0.6)
    sp.add_argument("--mode", choices=["single", "cascade"], default="single",
                    help="single — хост+эксперт; cascade — с эскалацией к сильному хосту (P1)")
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmd_demo)

    return p


def main(argv=None) -> int:
    ns = build_parser().parse_args(argv)
    return int(ns.func(ns))


if __name__ == "__main__":
    sys.exit(main())
