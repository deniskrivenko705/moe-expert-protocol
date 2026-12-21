"""Референсный адаптер UEA для Transformers-хостов.

MVP: per-request routing (per-token routing — Phase 2, см. docs/ROADMAP.md).
Эксперт применяется как LoRA-дельта к линейным модулям, отобранным
slot-mapper'ом по шаблону из манифеста; при низкой уверенности роутера
или fallback-решении эксперт деактивируется и работает хост.

Модуль импортируется без torch/transformers; зависимости нужны только при
фактическом использовании (см. docs/REAL_HOST_GUIDE.md).
"""

from __future__ import annotations

import fnmatch
import importlib

from uea.core.manifest import load_manifest
from uea.packaging import sft
from uea.routing.router import LightweightRouter
from uea.routing.token_accounting import TokenAccounting
from uea.telemetry.events import TelemetryWriter, make_event


class TransformersExpertAdapter:
    """Подключение moe-expert/1 пакета к HF-модели.

    Пример::

        adapter = TransformersExpertAdapter(model, tokenizer, "expert/",
                                            telemetry_writer=writer)
        preds = adapter.predict(["текст запроса", ...], task_id="t1")
    """

    def __init__(
        self,
        model,
        tokenizer,
        package_dir,
        router: LightweightRouter | None = None,
        budget: int = 1,
        confidence_threshold: float = 0.6,
        telemetry_writer: TelemetryWriter | None = None,
        accounting: TokenAccounting | None = None,
    ):
        torch = importlib.import_module("torch")  # noqa: F841 — проверка наличия
        self.torch = torch
        self.model = model
        self.tokenizer = tokenizer
        self.manifest = load_manifest(f"{package_dir}/manifest.json")
        self.tensors = sft.load(f"{package_dir}/weights.safetensors")
        self.router = router or LightweightRouter.from_package(
            package_dir, confidence_threshold=confidence_threshold, budget=budget
        )
        self.telemetry = telemetry_writer
        self.accounting = accounting or TokenAccounting()
        self._active = False
        self._wrapped = []
        self._register_expert_modules()

    # --------------------- упаковка дельты в модули хоста --------------- #
    def _register_expert_modules(self) -> None:
        patterns = list(self.manifest.get("slot_mapping", {}).get("target_modules", []))
        torch = self.torch
        named = dict(self.model.named_modules())
        matched = []
        for pattern in patterns:
            hits = [n for n in named if fnmatch.fnmatchcase(n, pattern)]
            matched.extend(hits)
        if not matched:
            raise KeyError(f"slot_mapping.target_modules не совпали ни с одним модулем: {patterns}")
        self.A = self.torch.as_tensor(self.tensors["lora.down"], dtype=torch.float32)  # (r, d_in [+1 bias])
        self.B = self.torch.as_tensor(self.tensors["lora.up"], dtype=torch.float32)    # (d_out, r)
        self.scaling = float(self.tensors["lora.scaling"].reshape(-1)[0])
        for name in matched:
            module = named[name]
            parent_name, _, leaf = name.rpartition(".")
            parent = named[parent_name] if parent_name else self.model
            lora = _LoraDeltaModule(module, self.A, self.B, self.scaling, self)
            setattr(parent, leaf, lora)
            self._wrapped.append((name, module, lora))

    def set_active(self, active: bool) -> None:
        self._active = bool(active)
        for _, _, lora in self._wrapped:
            lora.enabled = self._active

    def restore_modules(self) -> None:
        """Вернуть хост в исходное состояние (отключить эксперт полностью)."""
        named = dict(self.model.named_modules())
        for name, module, _ in self._wrapped:
            parent_name, _, leaf = name.rpartition(".")
            parent = named[parent_name] if parent_name else self.model
            setattr(parent, leaf, module)
        self._wrapped.clear()

    # ----------------------------- инференс ----------------------------- #
    def _featurize(self, texts, device=None):
        """Средний вектор последнего скрытого слоя (детерминированный
        фичерайзер роутинга MVP; per-token фичи — Phase 2)."""
        import torch

        enc = self.tokenizer(list(texts), return_tensors="pt", padding=True, truncation=True)
        was_training = self.model.training
        self.model.eval()
        with torch.no_grad():
            out = self.model(**enc, output_hidden_states=True)
        if was_training:
            self.model.train()
        hidden = out.hidden_states[-1]                      # (B, T, d)
        mask = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
        return pooled.cpu().numpy(), enc

    def predict(self, texts, task_id: str = "task", budget: int | None = None):
        """Per-request маршрутизируемый инференс: для каждого примера —
        решение роутера, активация эксперта либо fallback на хост."""
        torch = self.torch
        import numpy as np

        features, enc = self._featurize(texts)
        input_ids = enc["input_ids"].tolist()
        decisions = self.router.route_batch(input_ids, features=features, budget=budget)
        preds = []
        for i, (text, decision) in enumerate(zip(texts, decisions)):
            self.set_active(decision.routed)
            row = {k: v[i : i + 1] for k, v in enc.items()}
            with torch.no_grad():
                out = self.model(**row)
            next_logits = out.logits[0, -1, :] if hasattr(out, "logits") else out[0][0, -1, :]
            preds.append(next_logits.detach().cpu())
            if self.telemetry is not None:
                self.telemetry.write(
                    make_event(
                        task_id=task_id,
                        token_id=i,
                        expert_id=decision.expert_id,
                        router_score=decision.confidence,
                        budget=budget or self.router.budget,
                        latency_ms=0.0,
                        fallback=decision.fallback,
                        checksum=self.manifest.get("checksum"),
                        stage="final",
                        tokens_in=int(enc["attention_mask"][i].sum()),
                        tokens_out=1,
                        success=None,
                        meta={"routing_overhead_tokens": 0},
                    )
                )
            self.accounting.add_request(
                tokens_in=int(enc["attention_mask"][i].sum()),
                tokens_out=1,
                routing_overhead=0,
                expert_activated=decision.routed,
                success=True,
            )
        self.set_active(False)
        return preds

    def generate(self, texts, budget: int | None = None, **gen_kwargs):
        """Генерация с per-request активацией эксперта."""
        torch = self.torch
        features, enc = self._featurize(texts)
        decisions = self.router.route_batch(
            enc["input_ids"].tolist(), features=features, budget=budget
        )
        outputs = []
        for i, decision in enumerate(decisions):
            self.set_active(decision.routed)
            enc = self.tokenizer([texts[i]], return_tensors="pt")
            with torch.no_grad():
                out = self.model.generate(**enc, **gen_kwargs)
            outputs.append(out)
        self.set_active(False)
        return outputs


class _LoraDeltaModule:
    """Обёртка линейного модуля хоста: y = base(x) + scaling·B·A·[x;1]."""

    def __init__(self, base, A, B, scaling, adapter: "TransformersExpertAdapter"):
        self.base = base
        self.A = A
        self.B = B
        self.scaling = scaling
        self.adapter = adapter
        self.enabled = False
        # прозрачные атрибуты для совместимости с проверками HF
        self.weight = base.weight
        self.bias = base.bias

    def forward(self, x):
        y = self.base(x)
        if self.enabled:
            t = self.adapter.torch
            x_in = x
            if self.A.shape[1] == x.shape[-1] + 1:
                ones = t.ones(*x.shape[:-1], 1, dtype=x.dtype, device=x.device)
                x_in = t.cat([x, ones], dim=-1)
            delta = (x_in @ self.A.T) @ self.B.T
            y = y + self.scaling * delta
        return y

    def __call__(self, x):
        return self.forward(x)
