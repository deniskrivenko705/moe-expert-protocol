"""Лёгкий per-token/per-request роутер: confidence gating, budget-aware
top-any, обязательный fallback на хост.

Соответствует интерфейсу Router API из спецификации::

    route(token_batch, host_state, expert_registry, budget)
        -> {expert_ids, weights, fallback, confidence}

Два режима оценки уместности эксперта:

1. ``token-mask`` (основной, per-token): эксперт декларирует битовую маску
   доменного словаря (``routing.domain_token_mask``); score — доля токенов
   примера из словаря эксперта. Дёшево, интерпретируемо, доступно на
   уровне отдельного токена (база для per-token routing в Phase 2).
2. ``cosine`` (статистический): score = cos(f, c_dom) − cos(f, c_gen)
   по центроидам из пакета; требует признаки от хоста.

Эксперты с вероятностью ниже порога confidence отбрасываются, из
оставшихся берётся не более ``budget`` (top-any), веса — softmax.
Если ни один не допущен — fallback на хост.

Горячий путь возвращает ``BatchRouteDecisions`` (массивы numpy, без
по-строчных Python-объектов); отдельные ``RouteDecision`` строятся лениво
по индексу — это держит оверхед роутера на уровне сервиса.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from uea.errors import RoutingError


def _sigmoid(x: np.ndarray) -> np.ndarray:
    out = np.empty_like(x, dtype=float)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[~pos])
    out[~pos] = ex / (1.0 + ex)
    return out


@dataclass
class ExpertRouteEntry:
    """Routing-описание одного эксперта (из routing-тензоров пакета)."""

    expert_id: str
    centroid_domain: np.ndarray | None
    centroid_general: np.ndarray | None
    alpha: float
    threshold: float
    domain_token_mask: np.ndarray | None = None  # (vocab_size,) из {0, 1}

    @property
    def mode(self) -> str:
        return "token-mask" if self.domain_token_mask is not None else "cosine"


@dataclass(frozen=True)
class RouteDecision:
    """Решение роутера для одного элемента батча (публичный API)."""

    expert_id: str | None
    routed: bool
    confidence: float
    score: float
    expert_scores: dict[str, float] = field(default_factory=dict)
    weights: dict[str, float] = field(default_factory=dict)

    @property
    def fallback(self) -> bool:
        return not self.routed


@dataclass
class BatchRouteDecisions:
    """Векторизованные решения роутера по всему батчу.

    Горячие поля — numpy-массивы; per-row ``RouteDecision`` строится лениво
    через ``batch[i]`` (для телеметрии/верификатора/отладки).
    """

    entries: list[ExpertRouteEntry]
    order: np.ndarray        # (n, k) индексы экспертов, лучшие первыми
    top_p: np.ndarray        # (n, k) вероятности кандидатов (-inf у отклонённых)
    valid: np.ndarray        # (n, k) кандидат допущен
    routed: np.ndarray       # (n,)  активировать ли эксперта
    weights: np.ndarray      # (n, k) softmax-веса смеси по допущенным кандидатам
    confidence: np.ndarray   # (n,)
    score: np.ndarray        # (n,)
    scores_all: np.ndarray   # (n, E) вероятности по всем экспертам
    S: np.ndarray            # (n, E) сырые score
    confidence_threshold: float
    budget: int

    @property
    def routed_mask(self) -> np.ndarray:
        return self.routed

    @property
    def fallback_mask(self) -> np.ndarray:
        return ~self.routed

    @property
    def expert_ids(self) -> list[str | None]:
        ids = [e.expert_id for e in self.entries]
        return [ids[self.order[i, 0]] if self.routed[i] else None for i in range(len(self))]

    def weights_of(self, i: int) -> dict[str, float]:
        ids = [e.expert_id for e in self.entries]
        if not self.routed[i]:
            return {}
        return {
            ids[int(self.order[i, k])]: float(self.weights[i, k])
            for k in range(self.order.shape[1])
            if self.valid[i, k]
        }

    def __len__(self) -> int:
        return len(self.routed)

    def __getitem__(self, i: int) -> RouteDecision:
        ids = [e.expert_id for e in self.entries]
        scores = dict(zip(ids, self.scores_all[i].tolist()))
        if self.routed[i]:
            first = int(self.order[i, 0])
            return RouteDecision(
                expert_id=ids[first],
                routed=True,
                confidence=float(self.confidence[i]),
                score=float(self.score[i]),
                expert_scores=scores,
                weights=self.weights_of(i),
            )
        top = int(np.argmax(self.scores_all[i]))
        return RouteDecision(
            expert_id=None,
            routed=False,
            confidence=float(self.confidence[i]),
            score=float(self.score[i]),
            expert_scores=scores,
            weights={},
        )

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]


class LightweightRouter:
    """Бюджетный top-any роутер над реестром экспертов."""

    def __init__(
        self,
        entries: list[ExpertRouteEntry],
        confidence_threshold: float = 0.6,
        budget: int = 1,
    ):
        if budget < 1:
            raise RoutingError("budget должен быть >= 1")
        self.entries = entries
        self.confidence_threshold = float(confidence_threshold)
        self.budget = int(budget)
        if entries:
            self._cd = np.stack([np.asarray(e.centroid_domain, dtype=float) for e in entries])
            self._cg = np.stack([np.asarray(e.centroid_general, dtype=float) for e in entries])
            for M in (self._cd, self._cg):
                n = np.linalg.norm(M, axis=1, keepdims=True)
                n[n == 0] = 1.0
                M /= n
            self._masks = [None if e.domain_token_mask is None else np.asarray(e.domain_token_mask) for e in entries]
        else:
            self._cd = self._cg = np.zeros((0, 0))
            self._masks = []

    # ------------------------------------------------------------------ #
    @classmethod
    def from_package(cls, package_dir, confidence_threshold: float = 0.6, budget: int = 1) -> "LightweightRouter":
        from uea.packaging.exporter import load_package

        pkg = load_package(package_dir)
        t = pkg.tensors
        for key in ("routing.alpha", "routing.threshold"):
            if key not in t:
                raise RoutingError(f"в пакете нет routing-тензора {key}: {package_dir}")
        mask = np.asarray(t["routing.domain_token_mask"]).astype(float) if "routing.domain_token_mask" in t else None
        entry = ExpertRouteEntry(
            expert_id=pkg.manifest["expert_id"],
            centroid_domain=np.asarray(t["routing.centroid_domain"], dtype=float) if "routing.centroid_domain" in t else None,
            centroid_general=np.asarray(t["routing.centroid_general"], dtype=float) if "routing.centroid_general" in t else None,
            alpha=float(np.asarray(t["routing.alpha"]).reshape(-1)[0]),
            threshold=float(np.asarray(t["routing.threshold"]).reshape(-1)[0]),
            domain_token_mask=mask,
        )
        if entry.mode == "cosine" and (entry.centroid_domain is None or entry.centroid_general is None):
            raise RoutingError("в пакете нет ни domain_token_mask, ни центроидов для cosine-режима")
        return cls([entry], confidence_threshold=confidence_threshold, budget=budget)

    @classmethod
    def from_registry(cls, registry_dir, confidence_threshold: float = 0.6, budget: int = 1) -> "LightweightRouter":
        registry_dir = Path(registry_dir)
        index_path = registry_dir / "index.json"
        if not index_path.is_file():
            raise RoutingError(f"реестр не найден: {registry_dir}")
        index = json.loads(index_path.read_text(encoding="utf-8"))
        entries = []
        for e in index.get("experts", []):
            if e.get("status") not in ("admitted", "admitted_provisional"):
                continue
            entries.append(cls.from_package(e["path"], confidence_threshold=1.0, budget=1).entries[0])
        return cls(entries, confidence_threshold=confidence_threshold, budget=budget)

    # ------------------------------------------------------------------ #
    def _scores_mask_mode(self, token_lists) -> np.ndarray:
        """(n, E) матрица долей доменных токенов, векторизованно."""
        n = len(token_lists)
        out = np.zeros((n, len(self.entries)), dtype=np.float64)
        lengths = np.fromiter((len(t) for t in token_lists), dtype=np.int64, count=n)
        has_tokens = lengths > 0
        if not has_tokens.any():
            return out
        rows_with_tokens = np.nonzero(has_tokens)[0]
        flat = np.concatenate([np.asarray(token_lists[i], dtype=np.int64) for i in rows_with_tokens])
        seg = np.repeat(rows_with_tokens, lengths[rows_with_tokens])
        denom = np.maximum(lengths, 1)
        for e, m in enumerate(self._masks):
            if m is None:
                continue
            sums = np.bincount(seg, weights=m[flat], minlength=n)
            out[:, e] = sums / denom
        return out

    def _scores_cosine_mode(self, features) -> np.ndarray:
        F = np.asarray(features, dtype=float)
        if F.ndim == 1:
            F = F[None, :]
        norms = np.linalg.norm(F, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        Fn = F / norms
        return Fn @ self._cd.T - Fn @ self._cg.T  # (n, E)

    def route_batch(
        self,
        token_lists=None,
        features=None,
        budget: int | None = None,
        confidence_threshold: float | None = None,
    ) -> BatchRouteDecisions:
        budget = self.budget if budget is None else int(budget)
        conf = self.confidence_threshold if confidence_threshold is None else float(confidence_threshold)
        if token_lists is None and features is None:
            raise RoutingError("нужны token_lists (token-mask режим) или features (cosine режим)")
        n = len(token_lists) if token_lists is not None else len(features)
        nE = len(self.entries)
        ksel = max(1, min(budget, nE))

        if nE == 0 or n == 0:
            return BatchRouteDecisions(
                entries=list(self.entries),
                order=np.zeros((max(n, 0), ksel), dtype=int),
                top_p=np.full((max(n, 0), ksel), -np.inf),
                valid=np.zeros((max(n, 0), ksel), dtype=bool),
                routed=np.zeros(max(n, 0), dtype=bool),
                weights=np.zeros((max(n, 0), ksel)),
                confidence=np.zeros(max(n, 0)),
                score=np.zeros(max(n, 0)),
                scores_all=np.zeros((max(n, 0), nE)),
                S=np.zeros((max(n, 0), nE)),
                confidence_threshold=conf,
                budget=budget,
            )

        if token_lists is not None and any(m is not None for m in self._masks):
            S = self._scores_mask_mode(token_lists)
        elif features is not None:
            S = self._scores_cosine_mode(features)
        else:
            raise RoutingError("нужны token_lists (token-mask режим) или features (cosine режим)")

        alpha = np.array([e.alpha for e in self.entries])
        thr = np.array([e.threshold for e in self.entries])
        P = _sigmoid(alpha[None, :] * (S - thr[None, :]))   # (n, E)
        admitted = P >= conf

        # Векторизованный top-any: кандидаты с -inf, сортировка по убыванию.
        Pe = np.where(admitted, P, -np.inf)
        order = np.argsort(-Pe, axis=1, kind="stable")[:, :ksel]     # (n, k)
        top_p = np.take_along_axis(Pe, order, axis=1)               # (n, k)
        valid = np.isfinite(top_p)
        routed = valid.any(axis=1)

        rows = np.arange(n)
        first = order[:, 0]
        confidence = np.where(routed, np.where(valid[:, 0], top_p[:, 0], 0.0), P[rows, np.argmax(P, axis=1)])
        score = np.where(routed, S[rows, first], S[rows, np.argmax(P, axis=1)])

        # softmax-веса смеси по допущенным кандидатам
        ps_safe = np.where(valid, top_p, -np.inf)
        mx = np.max(ps_safe, axis=1, keepdims=True)
        mx[~np.isfinite(mx)] = 0.0
        ex = np.exp(ps_safe - mx) * valid
        wsum = ex.sum(axis=1, keepdims=True)
        wsum[wsum == 0] = 1.0
        W = ex / wsum

        return BatchRouteDecisions(
            entries=list(self.entries),
            order=order,
            top_p=top_p,
            valid=valid,
            routed=routed,
            weights=W,
            confidence=confidence,
            score=score,
            scores_all=P,
            S=S,
            confidence_threshold=conf,
            budget=budget,
        )

    def route_single(self, token_lists=None, features=None, budget=None, confidence_threshold=None) -> RouteDecision:
        batch = self.route_batch(token_lists, features=features, budget=budget, confidence_threshold=confidence_threshold)
        return batch[0]
