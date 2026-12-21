"""Синтетический хост-модель: случайное встраивание + ReLU-скрытый слой +
линейная голова, обученная взвешенным риджем ТОЛЬКО на общих задачах и на
доменных примерах с замаскированной лексикой (без жаргона). Это модель
«без доменной специализации»: на общих задачах она хороша, в домене — нет.

Полностью детерминирована (seeded), работает на numpy, сохраняется в npz
без pickle.
"""

from __future__ import annotations

import hashlib
import io
import json
from dataclasses import dataclass

import numpy as np

from uea.bench.tasks import N_CLASSES, VOCAB_SIZE, mask_domain_signature


@dataclass
class SyntheticHost:
    """Хост в float32: вычислительная масса близка к слою реальной модели,
    чтобы оверхед роутера измерялся честно, а не на микро-тензорах."""

    embeddings: np.ndarray   # (V, dim) float32
    W1: np.ndarray           # (dim+1, hidden) float32
    W2: np.ndarray           # (hidden+1, n_classes) float32
    intent_names: list[str]
    tokenizer_hash: str
    dim: int
    hidden: int
    n_classes: int

    # ------------------------------ инференс ---------------------------- #
    def featurize_batch(self, token_lists) -> np.ndarray:
        """Среднее векторное представление токенов (векторизованно)."""
        n = len(token_lists)
        dim = self.embeddings.shape[1]
        F = np.zeros((n, dim), dtype=np.float32)
        lengths = np.fromiter((len(t) for t in token_lists), dtype=np.int64, count=n)
        has = lengths > 0
        if not has.any():
            return F
        rows = np.nonzero(has)[0]
        flat = np.concatenate([np.asarray(token_lists[i], dtype=np.int64) for i in rows])
        gathered = self.embeddings[flat]
        starts = np.cumsum(lengths[rows])[:-1]
        reduce_at = np.concatenate([[0], starts]) if len(starts) else np.zeros(1, dtype=np.int64)
        sums = np.add.reduceat(gathered, reduce_at, axis=0)
        F[rows] = sums / lengths[rows][:, None].astype(np.float32)
        return F

    def logits_from_features(self, F: np.ndarray) -> np.ndarray:
        F = np.asarray(F, dtype=np.float32)
        n = F.shape[0]
        X = np.hstack([F, np.ones((n, 1), dtype=np.float32)])
        H = np.maximum(X @ self.W1, np.float32(0.0))
        X2 = np.hstack([H, np.ones((n, 1), dtype=np.float32)])
        return X2 @ self.W2

    def predict_batch(self, token_lists) -> list[int]:
        F = self.featurize_batch(token_lists)
        return [int(v) for v in np.argmax(self.logits_from_features(F), axis=1)]

    # --------------------------- сериализация --------------------------- #
    def checkpoint_bytes(self) -> bytes:
        buf = io.BytesIO()
        np.savez(
            buf,
            embeddings=self.embeddings,
            W1=self.W1,
            W2=self.W2,
            intent_names=np.array("|".join(self.intent_names)),
            tokenizer_hash=np.array(self.tokenizer_hash),
            dim=np.array(self.dim),
            hidden=np.array(self.hidden),
            n_classes=np.array(self.n_classes),
        )
        return buf.getvalue()

    def save(self, path) -> None:
        path = str(path)
        with open(path, "wb") as f:
            f.write(self.checkpoint_bytes())

    @classmethod
    def load(cls, path) -> "SyntheticHost":
        with np.load(str(path), allow_pickle=False) as z:
            return cls(
                embeddings=z["embeddings"],
                W1=z["W1"],
                W2=z["W2"],
                intent_names=str(z["intent_names"]).split("|"),
                tokenizer_hash=str(z["tokenizer_hash"]),
                dim=int(z["dim"]),
                hidden=int(z["hidden"]),
                n_classes=int(z["n_classes"]),
            )

    def checkpoint_sha256(self) -> str:
        return "sha256:" + hashlib.sha256(self.checkpoint_bytes()).hexdigest()


def build_host(
    data,
    vocab: list[str],
    seed: int = 101,
    dim: int = 384,
    hidden: int = 2048,
    ridge: float = 1.0,
    domain_subsample: int = 300,
    domain_weight: float = 0.3,
    mask_domain: bool = True,
) -> SyntheticHost:
    """Построить хост: случайные фичи, голова — взвешенный ридж на общих
    задачах + маскированных доменных примерах.

    ``mask_domain=False`` строит «сильный» хост (стенд дорогого генерала
    для каскада, P1 ревизии): обучен на немаскированных доменных данных,
    с большим dim/hidden и весом домена.
    """
    rng = np.random.default_rng(seed)
    embeddings = rng.normal(0.0, 0.4, (VOCAB_SIZE, dim)).astype(np.float32)
    W1 = rng.normal(0.0, 0.5, (dim + 1, hidden)).astype(np.float32)

    mask_rng = np.random.default_rng(seed + 7)

    def _F(rows, mask: bool = False) -> np.ndarray:
        out = np.zeros((len(rows), dim), dtype=np.float32)
        for i, row in enumerate(rows):
            toks = mask_domain_signature(row.tokens, mask_rng) if (mask and mask_domain) else row.tokens
            if toks:
                out[i] = embeddings[np.asarray(toks, dtype=int)].mean(axis=0)
        return out

    def _H(F: np.ndarray) -> np.ndarray:
        n = F.shape[0]
        X = np.hstack([F, np.ones((n, 1), dtype=np.float32)])
        return np.maximum(X @ W1, np.float32(0.0))

    Hg = _H(_F(data.general_train))
    sub = mask_rng.choice(len(data.domain_train), size=min(domain_subsample, len(data.domain_train)), replace=False)
    Hd = _H(_F([data.domain_train[i] for i in sub], mask=True))

    X = np.vstack([
        np.hstack([Hg, np.ones((len(Hg), 1), dtype=np.float32)]),
        np.hstack([Hd, np.ones((len(Hd), 1), dtype=np.float32)]),
    ]).astype(np.float64)
    T = np.zeros((len(X), N_CLASSES))
    for j, row in enumerate(data.general_train):
        T[j, row.intent] = 1.0
    for j, idx in enumerate(sub):
        T[len(data.general_train) + j, data.domain_train[idx].intent] = 1.0
    w = np.concatenate([np.ones(len(Hg)), np.full(len(Hd), domain_weight)])

    A = X.T @ (X * w[:, None]) + ridge * np.eye(X.shape[1])
    b = X.T @ (T * w[:, None])
    W2 = np.linalg.solve(A, b).astype(np.float32)

    tokenizer_hash = "sha256:" + hashlib.sha256(
        json.dumps({"tokens": list(vocab)}, ensure_ascii=False).encode("utf-8")
    ).hexdigest()

    from uea.bench.tasks import INTENT_NAMES

    return SyntheticHost(
        embeddings=embeddings,
        W1=W1,
        W2=W2,
        intent_names=list(INTENT_NAMES),
        tokenizer_hash=tokenizer_hash,
        dim=dim,
        hidden=hidden,
        n_classes=N_CLASSES,
    )
