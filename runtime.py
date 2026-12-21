"""Референсный рантайм эксперта на хосте: активация LoRA-дельты,
маршрутизация и fallback. Используется синтетическим бенчмарком и
верификатором; для настоящих Transformers-хостов см.
``uea.adapter.transformers_adapter``.
"""

from __future__ import annotations

import numpy as np

from uea.packaging.exporter import load_package
from uea.routing.router import LightweightRouter


class ExpertRuntime:
    """Хост + эксперт: featurize → route → expert/host logits → предсказание."""

    def __init__(self, package, host, router: LightweightRouter):
        self.package = package
        self.host = host
        self.router = router
        t = package.tensors
        for key in ("lora.down", "lora.up", "lora.scaling"):
            if key not in t:
                raise ValueError(f"в пакете нет тензора {key}")
        self.A = np.asarray(t["lora.down"], dtype=float)      # (rank, hidden+1)
        self.B = np.asarray(t["lora.up"], dtype=float)        # (n_classes, rank)
        self.scaling = float(np.asarray(t["lora.scaling"]).reshape(-1)[0])

    @property
    def expert_id(self) -> str:
        return self.package.manifest["expert_id"]

    @classmethod
    def from_package(cls, package_dir, host, confidence_threshold: float = 0.6, budget: int = 1) -> "ExpertRuntime":
        pkg = load_package(package_dir)
        router = LightweightRouter.from_package(package_dir, confidence_threshold=confidence_threshold, budget=budget)
        return cls(pkg, host, router)

    # ------------------------------------------------------------------ #
    def featurize(self, token_lists) -> np.ndarray:
        return self.host.featurize_batch(token_lists)

    def expert_logits(self, F: np.ndarray) -> np.ndarray:
        """Логиты LoRA-эксперта: Δlogits = scaling · B·A·[f;1]."""
        F = np.asarray(F, dtype=float)
        n = F.shape[0]
        X = np.hstack([F, np.ones((n, 1))])
        return self.scaling * (X @ self.A.T) @ self.B.T

    def host_logits(self, F: np.ndarray) -> np.ndarray:
        return np.asarray(self.host.logits_from_features(F), dtype=float)

    def route_batch(self, token_lists=None, features=None, budget: int | None = None):
        return self.router.route_batch(token_lists, features=features, budget=budget)

    def predict_batch(self, token_lists, budget: int | None = None):
        """(предсказания, решения, итоговые логиты) для списка примеров."""
        F = self.featurize(token_lists)
        decisions = self.route_batch(token_lists, features=F, budget=budget)
        mask = decisions.routed_mask
        final = self.host_logits(F)
        if mask.any():
            el = self.expert_logits(F[mask])
            final = final.copy()
            final[mask] = el
        preds = np.argmax(final, axis=1)
        return preds, decisions, final
