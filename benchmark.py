"""Бенчмарк «хост без эксперта vs хост + эксперт».

Считает: доменный прирост, деградацию общих задач, точность роутинга,
токен-оверхед, latency-оверхед, cost per successful task; проверяет
приёмочные критерии MVP; пишет report.json и события телеметрии.
Все метрики качества детерминированы при фиксированном seed (latency —
величина времени исполнения и приводится как справочная).
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from uea.bench.acceptance import evaluate_acceptance
from uea.bench.ood import run_adversarial_evaluation, run_ood_evaluation
from uea.routing.accounting import AccountingMiddleware
from uea.routing.runtime import ExpertRuntime
from uea.routing.token_accounting import TokenAccounting
from uea.telemetry.events import TelemetryWriter, make_event


def _eval_host(host, rows):
    F = host.featurize_batch([r.tokens for r in rows])
    logits = host.logits_from_features(F)
    preds = np.argmax(logits, axis=1)
    labels = np.array([r.intent for r in rows])
    return preds, labels


def _eval_system(host, runtime: ExpertRuntime, rows, budget=None):
    token_lists = [r.tokens for r in rows]
    F = host.featurize_batch(token_lists)
    decisions = runtime.route_batch(token_lists, features=F, budget=budget)
    mask = decisions.routed_mask
    logits = np.empty((len(rows), host.n_classes), dtype=np.float32)
    fallback = ~mask
    if fallback.any():
        logits[fallback] = runtime.host_logits(F[fallback])
    if mask.any():
        logits[mask] = runtime.expert_logits(F[mask])
    preds = np.argmax(logits, axis=1)
    labels = np.array([r.intent for r in rows])
    return preds, decisions, labels


def run_benchmark(
    host,
    package_dir,
    data,
    seed: int = 13,
    out_dir=None,
    confidence_threshold: float = 0.6,
    budget: int = 1,
    telemetry_sample: int = 120,
    repeats: int = 5,
) -> dict:
    runtime = ExpertRuntime.from_package(package_dir, host, confidence_threshold=confidence_threshold, budget=budget)
    expert_id = runtime.expert_id
    checksum = runtime.package.manifest.get("checksum", "")

    host_dom_preds, dom_labels = _eval_host(host, data.domain_test)
    host_gen_preds, gen_labels = _eval_host(host, data.general_test)

    # ------------- system-поток через AccountingMiddleware ------------- #
    # Ревизия (P0): token accounting — слой рантайма, через который
    # проходит каждый вызов, а не постфактум-подсчёт по массивам.
    mw = AccountingMiddleware(runtime)
    dom_labels_arr = np.array([r.intent for r in data.domain_test])
    gen_labels_arr = np.array([r.intent for r in data.general_test])
    sys_dom_preds, dom_dec, _ = mw.predict_batch(
        [r.tokens for r in data.domain_test], budget=budget, task_prefix="dom",
        success_fn=lambda p, i: int(p[i]) == int(dom_labels_arr[i]),
    )
    sys_gen_preds, gen_dec, _ = mw.predict_batch(
        [r.tokens for r in data.general_test], budget=budget, task_prefix="gen",
        success_fn=lambda p, i: int(p[i]) == int(gen_labels_arr[i]),
    )

    domain_accuracy_host = float((host_dom_preds == dom_labels).mean())
    domain_accuracy_system = float((sys_dom_preds == dom_labels).mean())
    general_accuracy_host = float((host_gen_preds == gen_labels).mean())
    general_accuracy_system = float((sys_gen_preds == gen_labels).mean())

    routing_val_rows = data.routing_val
    _, rv_dec, _ = _eval_system(host, runtime, routing_val_rows, budget)
    routing_accuracy = float(np.mean([
        bool(routed) == r.is_domain for routed, r in zip(rv_dec.routed_mask, routing_val_rows)
    ]))
    fallback_rate_general = float(np.mean(gen_dec.fallback_mask))
    fallback_rate_domain = float(np.mean(dom_dec.fallback_mask))

    # ------------- routing_counts: полный учёт потоков (ревизия) -------- #
    # П. 2 ревизии: деградация general тривиальна, если general никогда не
    # доходит до эксперта — фиксируем счётчики явно и измеряем деградацию
    # на маршрутизированном подмножестве (если оно непусто).
    dom_tokens_arr = np.array([len(r.tokens) for r in data.domain_test], dtype=np.int64)
    gen_tokens_arr = np.array([len(r.tokens) for r in data.general_test], dtype=np.int64)
    dom_mask_arr = dom_dec.routed_mask
    gen_mask_arr = gen_dec.routed_mask

    general_degradation_on_routed = None
    if gen_mask_arr.any():
        h = float((host_gen_preds[gen_mask_arr] == gen_labels[gen_mask_arr]).mean())
        s = float((sys_gen_preds[gen_mask_arr] == gen_labels[gen_mask_arr]).mean())
        general_degradation_on_routed = round(max(0.0, 100.0 * (h - s)), 4)

    routing_counts = {
        "domain_total": int(len(dom_mask_arr)),
        "domain_routed_to_expert": int(dom_mask_arr.sum()),
        "domain_routed_to_host": int((~dom_mask_arr).sum()),
        "general_total": int(len(gen_mask_arr)),
        "general_routed_to_expert": int(gen_mask_arr.sum()),
        "general_fallback": int((~gen_mask_arr).sum()),
        "tokens_expert": int(dom_tokens_arr[dom_mask_arr].sum() + gen_tokens_arr[gen_mask_arr].sum()),
        "tokens_host": int(dom_tokens_arr[~dom_mask_arr].sum() + gen_tokens_arr[~gen_mask_arr].sum()),
        "tokens_routing": 0,
        "general_degradation_on_routed": general_degradation_on_routed,
        "note": (
            "MVP token-mask роутер не пропускает general-поток к эксперту, поэтому "
            "general_degradation_pp из quality измерена на 100% fallback-потоке; "
            "general_degradation_on_routed = null при пустом маршрутизированном "
            "подмножестве. Вред эксперта на general при ошибках роутера "
            "кванфицирован в разделе adversarial. tokens_routing=0 — свойство "
            "mask-роутера; бюджет SLM-роутера (≤5–10%) — Phase 2."
        ),
    }

    # ------------------------- token accounting ------------------------ #
    acc_host = TokenAccounting()
    for rows, preds in (
        (data.domain_test, host_dom_preds),
        (data.general_test, host_gen_preds),
    ):
        for r, p in zip(rows, preds):
            acc_host.add_request(len(r.tokens), 1, 0, False, bool(p == r.intent))
    sys_summary = mw.summary()
    host_summary = acc_host.summary()
    cost_host = host_summary["cost_units_per_successful_task"]
    cost_sys = sys_summary["cost_units_per_successful_task"]
    cost_reduction_pct = round(100.0 * (cost_host - cost_sys) / max(1e-9, cost_host), 4)

    # ----------------------------- latency ----------------------------- #
    combined = list(data.domain_test) + list(data.general_test)
    rng = np.random.default_rng(seed + 99)
    rows = [combined[i] for i in rng.permutation(len(combined))]
    batch_size = 128  # реалистичный serving-батч; оверхед роутера амортизируется
    batches = [rows[i : i + batch_size] for i in range(0, len(rows), batch_size)]

    def _timeit(fn):
        best = float("inf")
        for _ in range(repeats):
            t0 = time.perf_counter()
            for b in batches:
                fn(b)
            best = min(best, time.perf_counter() - t0)
        return best

    def host_fn(batch):
        return host.logits_from_features(host.featurize_batch([r.tokens for r in batch]))

    def sys_fn(batch):
        toks = [r.tokens for r in batch]
        F = host.featurize_batch(toks)
        decisions = runtime.route_batch(toks, features=F, budget=budget)
        mask = decisions.routed_mask
        logits = np.empty((len(toks), host.n_classes), dtype=np.float32)
        fb = ~mask
        if fb.any():
            logits[fb] = runtime.host_logits(F[fb])
        if mask.any():
            logits[mask] = runtime.expert_logits(F[mask])
        return logits

    # прогрев: холодный старт numpy/BLAS искажает первый замер и делал
    # latency-критерий нестабильным между прогонами
    for b in batches:
        host_fn(b)
        sys_fn(b)

    t_host = _timeit(host_fn)
    t_sys = _timeit(sys_fn)
    n_rows = len(rows)
    host_ms = t_host / n_rows * 1000.0
    sys_ms = t_sys / n_rows * 1000.0
    latency_overhead_pct = round(100.0 * (t_sys - t_host) / max(1e-9, t_host), 4)

    # ------------------- OOD-миры и adversarial-инъекции ---------------- #
    # П. 3 ревизии: «100% на test» может быть свойством одного генератора —
    # проверяем переносимость на других seed/параметрах и семантическом
    # сдвиге; п. 2 — кванфицируем вред при обходе роутера.
    ood = run_ood_evaluation(host, runtime)
    adversarial = run_adversarial_evaluation(host, runtime, data)

    # ----------------------------- telemetry ---------------------------- #
    out_dir = Path(out_dir) if out_dir else None
    if out_dir is not None:
        with TelemetryWriter(out_dir / "telemetry.jsonl") as writer:
            for i, r in enumerate(rows[:telemetry_sample]):
                t0 = time.perf_counter()
                F = host.featurize_batch([r.tokens])
                d = runtime.route_batch([r.tokens], features=F, budget=budget)[0]
                hl = runtime.host_logits(F)
                if d.routed:
                    hl = runtime.expert_logits(F)
                pred = int(np.argmax(hl, axis=1)[0])
                dt_ms = (time.perf_counter() - t0) * 1000.0
                writer.write(make_event(
                    task_id=f"bench-{seed}-{i}",
                    token_id=i,
                    expert_id=d.expert_id if d.routed else None,
                    router_score=round(float(d.confidence), 6),
                    budget=budget,
                    latency_ms=round(float(dt_ms), 4),
                    fallback=d.fallback,
                    checksum=checksum,
                    stage="final",
                    tokens_in=len(r.tokens),
                    tokens_out=1,
                    success=bool(pred == r.intent),
                    meta={"is_domain": bool(r.is_domain), "routing_overhead_tokens": 0},
                ))

    quality = {
        "domain_accuracy_host": round(domain_accuracy_host, 4),
        "domain_accuracy_system": round(domain_accuracy_system, 4),
        "domain_gain_pp": round(100.0 * (domain_accuracy_system - domain_accuracy_host), 4),
        "general_accuracy_host": round(general_accuracy_host, 4),
        "general_accuracy_system": round(general_accuracy_system, 4),
        "general_degradation_pp": round(100.0 * (general_accuracy_host - general_accuracy_system), 4),
        "routing_accuracy": round(routing_accuracy, 4),
        "fallback_rate_general": round(fallback_rate_general, 4),
        "fallback_rate_domain_low_conf": round(fallback_rate_domain, 4),
        "token_overhead_pct": sys_summary["routing_overhead_pct"],
        "latency_overhead_pct": latency_overhead_pct,
    }

    # Свидетельство безвредности на general (парный критерий, анти-Goodhart):
    # либо непустое маршрутизированное подмножество с измеренной деградацией,
    # либо adversarial-проба, на которой роутер удержал mild-инъекцию.
    mild_holds = adversarial["injection_mild_40"]["routed_rate"] <= 0.01
    if routing_counts["general_routed_to_expert"] > 0:
        general_safety_evidence = "routed_subset"
    elif mild_holds:
        general_safety_evidence = "adversarial"
    else:
        general_safety_evidence = "none"
    quality["general_safety_evidence"] = general_safety_evidence
    acceptance = evaluate_acceptance(quality)
    report = {
        "meta": {
            "seed": seed,
            "package": str(package_dir),
            "expert_id": expert_id,
            "host": "synthetic-v1 (numpy)",
            "confidence_threshold": confidence_threshold,
            "budget": budget,
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        },
        "quality": quality,
        "routing_counts": routing_counts,
        "token_accounting": {"system": sys_summary, "host": host_summary},
        "cost": {
            "host_cost_per_successful_task": cost_host,
            "system_cost_per_successful_task": cost_sys,
            "reduction_pct": cost_reduction_pct,
            "formula": "(input + output + routing_overhead) / успешные задачи; единица — токен",
            "breakdown": {
                "tokens_expert": routing_counts["tokens_expert"],
                "tokens_host": routing_counts["tokens_host"],
                "tokens_routing": routing_counts["tokens_routing"],
            },
            "cost_model_note": (
                "учтены только токены; GPU-время, KV-кэш и загрузка SLM-роутера "
                "не моделируются — замер на реальном serving (vLLM/SGLang) — Phase 2"
            ),
        },
        "ood": ood,
        "adversarial": adversarial,
        "latency": {
            "host_ms_per_request": round(host_ms, 3),
            "system_ms_per_request": round(sys_ms, 3),
            "overhead_pct": latency_overhead_pct,
            "repeats": repeats,
            "batch_size": batch_size,
            "note": "время исполнения — справочная величина; в критерии воспроизводимости не входит",
        },
        "acceptance": acceptance,
        "acceptance_all_pass": all(e["pass"] for e in acceptance),
    }
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return report
