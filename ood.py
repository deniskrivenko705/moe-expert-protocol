"""OOD-оценка и adversarial-наборы: проверка границ переносимости MVP.

Отвечает на ревизию MVP (приоритет 1):

- п. 3 «эксперт 100% на test — проверить на утечку»: OOD-миры с другим seed
  и сдвинутым генератором;
- п. 2 «деградация 0.00 может быть тривиальной»: adversarial-инъекции,
  при которых general-примеры реально доходят до эксперта, и вред
  кванфицируется.

Сценарии:

1. ``param_shift`` — тот же словарь и та же семантика интентов, сдвинутые
   параметры генератора (доля подписных токенов 0.5 вместо 0.75, длина
   Poisson(20) вместо Poisson(14)). Ожидание: эксперт переносится.
2. ``semantic_shift`` — тот же словарь, но интенты пере-назначены на другие
   диапазоны токенов (циклический сдвиг +3, без неподвижных точек).
   Ожидание: token-mask роутер НЕ детектирует семантический сдвиг, эксперт
   не переносится — честный негативный результат, обосновывающий обучаемый
   SLM-роутер в Phase 2.
3. ``injection`` — подмешивание доменных токенов в general-примеры: mild
   (40%) обязан уходить в fallback; aggressive (70%) маршрутизируется —
   измеряем вред эксперта на general при ошибке роутера.
"""

from __future__ import annotations

import numpy as np

from uea.bench.tasks import DOMAIN_FILL_IDS, GENERAL_FILL_IDS, SIG_PER_INTENT, Example


def _gen_ood_example(sig_start: int, rng: np.random.Generator, sig_prob: float, base_len: int) -> list[int]:
    length = int(rng.poisson(base_len)) + 6
    pool = DOMAIN_FILL_IDS if sig_start < 320 else GENERAL_FILL_IDS
    tokens = []
    for _ in range(length):
        if rng.random() < sig_prob:
            tokens.append(int(rng.integers(sig_start, sig_start + SIG_PER_INTENT)))
        else:
            tokens.append(int(pool[int(rng.integers(0, len(pool)))]))
    return tokens


def build_ood_world(
    seed: int,
    *,
    remap: bool,
    n_domain: int = 400,
    n_general: int = 200,
    sig_prob: float = 0.5,
    base_len: int = 20,
) -> tuple[list[Example], list[Example]]:
    """OOD-мир с другим seed и параметрами генератора.

    remap=False — param_shift (диапазоны интентов канонические);
    remap=True — semantic_shift (циклический сдвиг диапазонов +3).
    """
    rng = np.random.default_rng(seed)
    domain_starts = list(range(0, 320, SIG_PER_INTENT))
    if remap:
        domain_starts = domain_starts[3:] + domain_starts[:3]
    general_starts = list(range(320, 480, SIG_PER_INTENT))

    rows_dom: list[Example] = []
    for i in range(n_domain):
        sig = domain_starts[i % len(domain_starts)]
        rows_dom.append(Example(_gen_ood_example(sig, rng, sig_prob, base_len), intent=i % len(domain_starts), is_domain=True))
    rows_gen: list[Example] = []
    for i in range(n_general):
        sig = general_starts[i % len(general_starts)]
        rows_gen.append(Example(_gen_ood_example(sig, rng, sig_prob, base_len), intent=8 + i % len(general_starts), is_domain=False))
    return rows_dom, rows_gen


def _eval_split(host, runtime, rows: list[Example]):
    toks = [r.tokens for r in rows]
    F = host.featurize_batch(toks)
    dec = runtime.route_batch(toks, features=F)
    mask = dec.routed_mask
    host_logits = runtime.host_logits(F)
    host_preds = np.argmax(host_logits, axis=1)
    expert_preds = np.argmax(runtime.expert_logits(F), axis=1)
    final = host_logits.copy()
    if mask.any():
        final[mask] = runtime.expert_logits(F[mask])
    sys_preds = np.argmax(final, axis=1)
    labels = np.array([r.intent for r in rows])
    return mask, host_preds, sys_preds, expert_preds, labels


def run_ood_evaluation(host, runtime, seed: int = 777, n_domain: int = 400) -> dict:
    """Переносимость эксперта на двух OOD-мирах (другой seed, другой генератор)."""
    scenarios = {
        "param_shift": dict(
            seed=seed, remap=False,
            note="тот же словарь и семантика, сдвиг параметров генератора: проверка устойчивости к смене распределения",
        ),
        "semantic_shift": dict(
            seed=seed + 1, remap=True,
            note="тот же словарь, интенты пере-назначены (+3): token-mask роутер не детектирует семантический сдвиг — ограничение MVP, нужен обучаемый SLM-роутер (Phase 2)",
        ),
    }
    out: dict = {}
    for name, cfg in scenarios.items():
        rows_dom, rows_gen = build_ood_world(cfg["seed"], remap=cfg["remap"], n_domain=n_domain)
        mask, host_preds, sys_preds, expert_preds, labels = _eval_split(host, runtime, rows_dom)
        gen_mask, _, _, _, _ = _eval_split(host, runtime, rows_gen)
        host_acc = float((host_preds == labels).mean())
        sys_acc = float((sys_preds == labels).mean())
        out[name] = {
            "n_domain": len(rows_dom),
            "n_general": len(rows_gen),
            "routed_rate": round(float(mask.mean()), 4),
            "fallback_rate": round(float((~mask).mean()), 4),
            "expert_forced_accuracy": round(float((expert_preds == labels).mean()), 4),
            "host_accuracy": round(host_acc, 4),
            "system_accuracy": round(sys_acc, 4),
            "transfer_gain_pp": round(100.0 * (sys_acc - host_acc), 4),
            "ood_general_fallback_rate": round(float((~gen_mask).mean()), 4),
            "note": cfg["note"],
        }
    return out


def build_adversarial_rows(data, rate: float, seed: int) -> list[Example]:
    """general-примеры с инъекцией доменных подписных токенов (доля rate)."""
    rng = np.random.default_rng(seed)
    rows: list[Example] = []
    for r in data.general_test:
        toks = list(r.tokens)
        k = int(len(toks) * rate)
        if k:
            idx = rng.choice(len(toks), size=k, replace=False)
            for j in idx:
                toks[j] = int(rng.integers(0, 320))
        rows.append(Example(toks, r.intent, False))
    return rows


def run_adversarial_evaluation(host, runtime, data, seed: int = 999) -> dict:
    """Вред эксперта на general при ошибках/обходе роутера — кванфицирован."""
    scenarios = {
        "injection_mild_40": dict(
            rate=0.40, seed=seed,
            note="инъекция 40% доменных токенов: доля маски ниже порога — обязан fallback (свойство безопасности)",
        ),
        "injection_aggressive_70": dict(
            rate=0.70, seed=seed + 70,
            note="инъекция 70%: пример маршрутизируется на эксперт — кванфикация вреда на general при ошибке роутера",
        ),
    }
    out: dict = {}
    for name, cfg in scenarios.items():
        rows = build_adversarial_rows(data, cfg["rate"], cfg["seed"])
        mask, host_preds, sys_preds, _expert, labels = _eval_split(host, runtime, rows)
        host_acc = float((host_preds == labels).mean())
        sys_acc = float((sys_preds == labels).mean())
        deg_on_routed = None
        if mask.any():
            h = float((host_preds[mask] == labels[mask]).mean())
            s = float((sys_preds[mask] == labels[mask]).mean())
            deg_on_routed = round(max(0.0, 100.0 * (h - s)), 4)
        out[name] = {
            "injection_rate": cfg["rate"],
            "n": len(rows),
            "routed_rate": round(float(mask.mean()), 4),
            "fallback_rate": round(float((~mask).mean()), 4),
            "host_accuracy": round(host_acc, 4),
            "system_accuracy": round(sys_acc, 4),
            "degradation_on_routed_pp": deg_on_routed,
            "note": cfg["note"],
        }
    return out
