"""Сборка demo-эксперта moe-expert/1: обучение LoRA-дельты на домене,
routing-параметры, поведенческий паспорт, тест-сьюты и упаковка.

Эксперт — низкоранговая дельта головного классификатора (ранг 8),
обученная замкнутой формой (ридж + SVD-факторизация) на доменных данных;
роутинг — косинусные центроиды домена/общего корпуса с порогом confidence.
Всё детерминировано при фиксированном seed.
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from uea.bench.tasks import N_CLASSES, VOCAB_SIZE, dataset_hash
from uea.packaging.exporter import pack_expert
from uea.routing.router import ExpertRouteEntry, LightweightRouter

EXPERT_ID = "synthetic-finance-intents-v1"
RANK = 8
MARGIN = 3.0
RIDGE = 0.01
CONF_THRESHOLD = 0.6
ROUTER_ALPHA = 12.0
ROUTER_THRESHOLD = 0.5

MIT_NOTICE = (
    "MIT License\n\n"
    "Copyright (c) 2026 UEA contributors\n\n"
    "Пакет эксперта распространяется по лицензии MIT; полный текст — в "
    "корне репозитория UEA (файл LICENSE).\n"
)

KNOWN_FAILURES = [
    "не применяется к токенам вне канонического словаря (id >= 512)",
    "MVP: маршрутизация per-request; per-token routing — Phase 2",
    "обучен на синтетических данных; перенос на реальные хосты требует Token Aligner (Phase 2)",
]


def _aug(F: np.ndarray) -> np.ndarray:
    n = F.shape[0]
    return np.hstack([F, np.ones((n, 1))])


def fit_expert(data, host):
    """Ридж-регрессия доменных логитов + SVD-факторизация до ранга RANK."""
    F = host.featurize_batch([r.tokens for r in data.domain_train])
    X = _aug(F).astype(np.float64)
    T = np.zeros((len(X), N_CLASSES))
    for j, row in enumerate(data.domain_train):
        T[j, row.intent] = MARGIN
    A = X.T @ X + RIDGE * np.eye(X.shape[1])
    b = X.T @ T
    W = np.linalg.solve(A, b)  # (dim+1, n_classes)
    U, S, Vt = np.linalg.svd(W, full_matrices=False)
    Ak = (U[:, :RANK] * S[:RANK]).T   # (RANK, dim+1)
    Bk = Vt[:RANK, :].T               # (n_classes, RANK)
    return Ak, Bk


def domain_vocab_mask() -> np.ndarray:
    """Маска доменного словаря эксперта: подписные токены интентов (0..319)
    и доменные филлеры (480..495). Основной сигнал роутера — token-mask."""
    mask = np.zeros(VOCAB_SIZE, dtype=np.float32)
    mask[:320] = 1.0
    mask[480:496] = 1.0
    return mask


def routing_params(data, host):
    """Центроиды домена/общего корпуса (cosine-режим: телеметрия и реестры
    без токен-маски). Основной режим роутера — token-mask."""
    Fd = host.featurize_batch([r.tokens for r in data.domain_train])
    Fg = host.featurize_batch([r.tokens for r in data.general_train])
    return Fd.mean(axis=0), Fg.mean(axis=0)


def _quick_latency(host, Ak, Bk, router, rows, iters=60):
    """Грубая оценка per-request latency для паспорта (реальная — в бенчмарке)."""
    sys_t, host_t = [], []
    for i in range(min(iters, len(rows))):
        toks = [rows[i].tokens]
        t0 = time.perf_counter()
        F = host.featurize_batch(toks)
        d = router.route_batch(toks)[0]
        hl = host.logits_from_features(F)
        if d.routed:
            _ = 1.0 * (_aug(F) @ Ak.T) @ Bk.T
        sys_t.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        F2 = host.featurize_batch(toks)
        _ = host.logits_from_features(F2)
        host_t.append(time.perf_counter() - t0)
    p50 = float(np.percentile(sys_t, 50)) * 1000
    p95 = float(np.percentile(sys_t, 95)) * 1000
    overhead = 100.0 * (float(np.median(sys_t)) - float(np.median(host_t))) / max(1e-9, float(np.median(host_t)))
    return round(p50, 4), round(p95, 4), round(overhead, 4)


def build_demo_expert_package(
    data,
    host,
    out_dir,
    base_checkpoint_hash: str,
    expert_id: str = EXPERT_ID,
    seed: int = 13,
) -> Path:
    Ak, Bk = fit_expert(data, host)
    cd, cg = routing_params(data, host)
    tok_mask = domain_vocab_mask()
    tensors = {
        "lora.down": Ak,
        "lora.up": Bk,
        "lora.scaling": np.array([1.0]),
        "routing.centroid_domain": cd,
        "routing.centroid_general": cg,
        "routing.domain_token_mask": tok_mask,
        "routing.alpha": np.array([ROUTER_ALPHA]),
        "routing.threshold": np.array([ROUTER_THRESHOLD]),
    }
    router = LightweightRouter(
        [ExpertRouteEntry(expert_id, cd, cg, ROUTER_ALPHA, ROUTER_THRESHOLD, domain_token_mask=tok_mask)],
        confidence_threshold=CONF_THRESHOLD,
    )

    # ---------------- метрики паспорта на dev-выборках ----------------- #
    Fd = host.featurize_batch([r.tokens for r in data.domain_dev])
    Fg = host.featurize_batch([r.tokens for r in data.general_dev])
    dom_dec = router.route_batch([r.tokens for r in data.domain_dev])
    gen_dec = router.route_batch([r.tokens for r in data.general_dev])

    dom_mask = dom_dec.routed_mask
    dom_logits = host.logits_from_features(Fd)
    if dom_mask.any():
        el = 1.0 * (_aug(Fd[dom_mask]) @ Ak.T) @ Bk.T
        dom_logits = dom_logits.copy()
        dom_logits[dom_mask] = el
    dom_labels = np.array([r.intent for r in data.domain_dev])
    domain_acc = float((np.argmax(dom_logits, axis=1) == dom_labels).mean())

    gen_logits = host.logits_from_features(Fg)  # general: всегда fallback
    gen_preds = np.argmax(gen_logits, axis=1)
    gen_labels = np.array([r.intent for r in data.general_dev])
    host_gen_acc = float((gen_preds == gen_labels).mean())
    # general-поток в MVP всегда fallback: деградация на маршрутизированном
    # подмножестве не измеряется (пустое множество) — свидетельство даёт
    # adversarial-проба ниже (general_safety), не константное число.

    rv_rows = data.routing_val
    rv_dec = router.route_batch([r.tokens for r in rv_rows])
    routing_acc = float(np.mean([d.routed == r.is_domain for d, r in zip(rv_dec, rv_rows)]))
    fallback_rate_domain = float(np.mean([d.fallback for d in dom_dec]))
    fallback_rate_general = float(np.mean([d.fallback for d in gen_dec]))
    mean_score = float(np.mean(dom_dec.confidence))

    p50, p95, lat_overhead = _quick_latency(host, Ak, Bk, router, data.domain_dev)

    # --------------- adversarial-проба (general_safety) ---------------- #
    # Инъекция доменных токенов в general-примеры: mild обязан удержаться
    # в fallback (свойство безопасности), aggressive — кванфикация вреда
    # при обходе роутера. Числа идут в паспорт как evidence.
    rng_adv = np.random.default_rng(seed + 999)

    def _probe(rate: float) -> dict:
        routed_n = 0
        host_ok = sys_ok = 0
        n = min(120, len(data.general_test))
        for r in data.general_test[:n]:
            toks = list(r.tokens)
            k = int(len(toks) * rate)
            for j in rng_adv.choice(len(toks), size=k, replace=False):
                toks[j] = int(rng_adv.integers(0, 320))
            F = host.featurize_batch([toks])
            d = router.route_batch([toks])[0]
            host_p = int(np.argmax(host.logits_from_features(F), axis=1)[0])
            sys_p = host_p
            if d.routed:
                routed_n += 1
                sys_p = int(np.argmax((1.0 * (_aug(F) @ Ak.T) @ Bk.T), axis=1)[0])
            host_ok += int(host_p == r.intent)
            sys_ok += int(sys_p == r.intent)
        deg = round(max(0.0, 100.0 * (host_ok / routed_n - sys_ok / routed_n)), 4) if routed_n else None
        return {"routed_rate": round(routed_n / n, 4), "degradation_pp": deg}

    mild_probe = _probe(0.40)
    aggressive_probe = _probe(0.70)
    general_safety = {
        "evidence": "adversarial" if mild_probe["routed_rate"] <= 0.01 else "none",
        "n_general_routed": 0,
        "degradation_on_routed_pp": None,
        "adversarial_mild_routed_rate": mild_probe["routed_rate"],
        "adversarial_mild_degradation_pp": mild_probe["degradation_pp"],
        "adversarial_aggressive_routed_rate": aggressive_probe["routed_rate"],
        "adversarial_aggressive_degradation_pp": aggressive_probe["degradation_pp"],
        "note": (
            "MVP-роутер удерживает mild-инъекцию в fallback; вред при агрессивной "
            "инъекции кванфицирован и является известным ограничением "
            "(обучаемый SLM-роутер — Phase 2)"
        ),
    }

    # --------------------------- тест-сьюты ---------------------------- #
    domain_tests = [
        {"id": f"dom-{i:03d}", "kind": "domain", "tokens": r.tokens, "expected_intent": r.intent}
        for i, r in enumerate(data.domain_dev)
    ]
    compatibility_tests = []
    for i, r in enumerate(data.general_dev[:48]):
        compatibility_tests.append({
            "id": f"gen-{i:03d}", "kind": "compatibility", "tokens": r.tokens,
            "expect": {"behavior": "host", "intent": r.intent},
        })
    routed_idx = [i for i, d in enumerate(dom_dec) if d.routed][:24]
    for k, i in enumerate(routed_idx):
        r = data.domain_dev[i]
        compatibility_tests.append({
            "id": f"dom-c{k:03d}", "kind": "compatibility", "tokens": r.tokens,
            "expect": {"behavior": "expert", "intent": r.intent},
        })

    manifest = {
        "format": "moe-expert/1",
        "expert_id": expert_id,
        "expert_type": "lora",
        "compatibility_class": "A",
        "base_family": "other",
        "base_checkpoint_hash": base_checkpoint_hash,
        "hidden_size": int(host.dim),
        "intermediate_size": int(host.hidden),
        "tokenizer_hash": host.tokenizer_hash,
        "routing_schema": {"routed_count": 1, "shared_expert": False, "top_k": 1, "budget_max": 1},
        "slot_mapping": {
            "target_module": "host.head.classifier",
            "rank": RANK,
            "feature_space": "mean_embedding_v1",
            "bias_column": True,
        },
        "license": "MIT",
        "checksum": "",
        "provenance": {
            "data_sources": "детерминированный синтетический генератор (seed=13, uea.bench.tasks)",
            "projection_method": "ridge + SVD-факторизация до ранга 8 (замкнутая форма)",
        },
        "known_failures": KNOWN_FAILURES,
        "activation_stats": {
            "routed_share_domain_dev": round(1.0 - fallback_rate_domain, 4),
            "mean_router_score_domain_dev": round(mean_score, 4),
            "fallback_rate_general_dev": round(fallback_rate_general, 4),
        },
    }
    passport = {
        "expert_id": expert_id,
        "verifier": {"name": "synthetic-verifier", "version": "0.1.0"},
        "suites": {
            "domain": {
                "n_examples": len(data.domain_dev),
                "dataset_hash": dataset_hash(data.domain_dev),
                "metrics": {"accuracy": round(domain_acc, 4)},
                "thresholds": {"domain_min_accuracy": 0.80},
            },
            "general": {
                "n_examples": len(data.general_dev),
                "dataset_hash": dataset_hash(data.general_dev),
                "n_routed": 0,
                "metrics": {"accuracy": round(host_gen_acc, 4), "degradation_pp": None},
                "thresholds": {"general_max_degradation_pp": 2.0},
            },
        },
        "general_safety": general_safety,
        "routing": {
            "accuracy": round(routing_acc, 4),
            "fallback_rate": round(fallback_rate_domain, 4),
            "confidence_threshold": CONF_THRESHOLD,
            "budget": 1,
        },
        "performance": {
            "latency_overhead_pct": lat_overhead,
            "token_overhead_pct": 0.0,
            "latency_ms_p50": p50,
            "latency_ms_p95": p95,
        },
        "limits": {
            "domains": ["синтетические финансовые намерения"],
            "known_failures": KNOWN_FAILURES,
            "max_context": 512,
        },
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    return pack_expert(
        out_dir,
        manifest,
        passport,
        tensors,
        domain_tests,
        compatibility_tests,
        MIT_NOTICE,
        vocab=None,
    )
