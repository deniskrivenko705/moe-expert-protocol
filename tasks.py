"""Синтетические задачи: классификация намерений в «финансовом» домене
и четырёх общих доменах. Полностью детерминированы при фиксированном seed
(требование воспроизводимости). Лексика условная: важно лишь то, что
доменные и общие задачи используют непересекающиеся подписные токены,
поэтому базовый хост, обученный только на общих данных, слаб в домене —
как реальная base-модель без доменной специализации.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

import numpy as np

N_DOMAIN_INTENTS = 8
N_GENERAL_INTENTS = 4
SIG_PER_INTENT = 40
N_FILLERS = 16
N_CLASSES = N_DOMAIN_INTENTS + N_GENERAL_INTENTS
VOCAB_SIZE = N_CLASSES * SIG_PER_INTENT + 2 * N_FILLERS  # 512

INTENT_NAMES = [
    "risk", "liquidity", "margin", "derivatives", "credit", "fx", "reporting", "compliance",
    "weather", "sports", "travel", "cooking",
]

DOMAIN_FILL_IDS = list(range(480, 496))
GENERAL_FILL_IDS = list(range(496, 512))

# Вероятность подписного токена интента: определяет шумность задачи.
SIGNATURE_PROB = 0.75


@dataclass
class Example:
    tokens: list[int]
    intent: int
    is_domain: bool


@dataclass
class Dataset:
    domain_train: list[Example]
    domain_dev: list[Example]
    domain_test: list[Example]
    general_train: list[Example]
    general_dev: list[Example]
    general_test: list[Example]
    routing_val: list[Example]


def build_vocab() -> list[str]:
    """Текстовые формы токенов канонического словаря (id = позиция)."""
    names: list[str] = []
    for intent in range(N_DOMAIN_INTENTS):
        names.extend(f"{INTENT_NAMES[intent]}_s{k}" for k in range(SIG_PER_INTENT))
    for intent in range(N_GENERAL_INTENTS):
        names.extend(f"{INTENT_NAMES[N_DOMAIN_INTENTS + intent]}_s{k}" for k in range(SIG_PER_INTENT))
    names.extend(f"dfill_{i}" for i in range(N_FILLERS))
    names.extend(f"gfill_{i}" for i in range(N_FILLERS))
    assert len(names) == VOCAB_SIZE
    return names


def _gen_example(intent: int, rng: np.random.Generator) -> list[int]:
    is_domain = intent < N_DOMAIN_INTENTS
    length = int(rng.poisson(14)) + 6
    sig_start = intent * SIG_PER_INTENT
    fill = DOMAIN_FILL_IDS if is_domain else GENERAL_FILL_IDS
    tokens = []
    for _ in range(length):
        if rng.random() < SIGNATURE_PROB:
            tokens.append(int(rng.integers(sig_start, sig_start + SIG_PER_INTENT)))
        else:
            tokens.append(int(fill[int(rng.integers(0, len(fill)))]))
    return tokens


def _gen_split(rng: np.random.Generator, intents: list[int], n: int) -> list[Example]:
    rows = []
    for i in range(n):
        intent = int(intents[i % len(intents)])
        rows.append(Example(_gen_example(intent, rng), intent, intent < N_DOMAIN_INTENTS))
    return rows


def build_data(seed: int = 13, n_train: int = 900, n_dev: int = 200, n_test: int = 400, n_routing: int = 400) -> Dataset:
    domain_intents = list(range(N_DOMAIN_INTENTS))
    general_intents = list(range(N_DOMAIN_INTENTS, N_CLASSES))
    r = lambda k: np.random.default_rng(seed * 1000 + k)
    return Dataset(
        domain_train=_gen_split(r(1), domain_intents, n_train),
        domain_dev=_gen_split(r(2), domain_intents, n_dev),
        domain_test=_gen_split(r(3), domain_intents, n_test),
        general_train=_gen_split(r(4), general_intents, n_train),
        general_dev=_gen_split(r(5), general_intents, n_dev),
        general_test=_gen_split(r(6), general_intents, n_test),
        routing_val=_gen_split(r(7), domain_intents, n_routing // 2)
        + _gen_split(r(8), general_intents, n_routing // 2),
    )


def dataset_hash(rows: list[Example]) -> str:
    payload = json.dumps([[r.tokens, r.intent] for r in rows], separators=(",", ":")).encode("utf-8")
    return "sha256:" + hashlib.sha256(payload).hexdigest()


def mask_domain_signature(tokens: list[int], rng: np.random.Generator) -> list[int]:
    """Заменить подписные доменные токены на общие доменные филлеры —
    имитация «хост видел домен без жаргона»."""
    return [
        int(DOMAIN_FILL_IDS[int(rng.integers(0, len(DOMAIN_FILL_IDS)))]) if t < 320 else int(t)
        for t in tokens
    ]
