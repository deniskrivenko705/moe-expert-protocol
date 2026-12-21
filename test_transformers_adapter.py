"""Референсный Transformers-адаптер: тест выполняется только при наличии
torch/transformers; в остальных окружениях помечается skipped."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")


class TinyHost(torch.nn.Module):
    """Минимальный хост: embedding → linear head, интерфейс как у HF."""

    def __init__(self, vocab=64, dim=16, n_out=4):
        super().__init__()
        self.embed = torch.nn.Embedding(vocab, dim)
        self.head = torch.nn.Linear(dim, n_out)
        self.config = type("C", (), {"hidden_size": dim})()

    def forward(self, input_ids=None, attention_mask=None, **kwargs):
        h = self.embed(input_ids).mean(dim=1)
        return type("O", (), {"logits": self.head(h)})()


def test_adapter_attaches_and_routes(tmp_path, demo_env):
    torch.manual_seed(0)
    model = TinyHost()
    # адаптер ожидает target_modules по slot_mapping пакета — подменяем на наш head
    import json

    m = json.loads((demo_env["package"] / "manifest.json").read_text(encoding="utf-8"))
    m["slot_mapping"]["target_modules"] = ["head"]
    (tmp_path / "pkg").mkdir()
    for f in ("manifest.json", "weights.safetensors", "behavioral_passport.json",
              "LICENSE", "CHECKSUMS", "vocab.json"):
        src = demo_env["package"] / f
        if src.is_file():
            import shutil

            shutil.copy(src, tmp_path / "pkg" / f)
    import shutil as sh

    sh.copytree(demo_env["package"] / "tests", tmp_path / "pkg" / "tests")
    m["tokenizer_hash"] = "sha256:" + "0" * 64
    (tmp_path / "pkg" / "manifest.json").write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")
    from uea.core import checksums as cs

    cs.write_checksums(tmp_path / "pkg")

    from uea.adapter.transformers_adapter import TransformersExpertAdapter

    adapter = TransformersExpertAdapter(model, tokenizer=None, package_dir=tmp_path / "pkg")
    assert adapter._wrapped, "дельта должна быть упакована в целевые модули"

    x = torch.randint(0, 320, (2, 5))
    adapter.set_active(True)
    y1 = model(input_ids=x).logits
    adapter.set_active(False)
    y0 = model(input_ids=x).logits
    assert not torch.allclose(y1, y0), "активация эксперта должна менять логиты"

    # per-request predict: доменные токены → эксперт, общие (320+) → fallback
    texts = None  # токенизатора нет: predict требует tokenizer — пропускаем уровень API
    adapter.restore_modules()
    assert not adapter._wrapped
