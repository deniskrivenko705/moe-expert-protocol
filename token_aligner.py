"""Token Aligner: приведение токенов несовместимых токенизаторов.

MVP строит поверхностное выравнивание по нормализованной текстовой форме
токена (lowercase/strip); статистическое выравнивание по параллельным
пробам — Phase 2 (см. docs/ROADMAP.md). Таблица сериализуется в пакет
(alignments/token_map.json) и покрывается CHECKSUMS.
"""

from __future__ import annotations

import json
from pathlib import Path

from uea.errors import PackageError


def _default_normalize(tok: str) -> str:
    return tok.strip().lower()


class TokenAligner:
    """Отображение id исходного токенизатора в id целевого."""

    def __init__(self, mapping: dict[int, int], src_vocab: list[str], dst_vocab: list[str], unk_dst_id: int):
        self.mapping = {int(k): int(v) for k, v in mapping.items()}
        self.src_vocab = list(src_vocab)
        self.dst_vocab = list(dst_vocab)
        self.unk_dst_id = int(unk_dst_id)
        self._src_hash = None
        self._dst_hash = None

    @classmethod
    def build(
        cls,
        src_vocab: list[str],
        dst_vocab: list[str],
        unk_dst_id: int = 0,
        normalize=_default_normalize,
    ) -> "TokenAligner":
        """Построить выравнивание по нормализованной форме токена."""
        dst_index: dict[str, int] = {}
        for i, tok in enumerate(dst_vocab):
            key = normalize(tok)
            if key not in dst_index:
                dst_index[key] = i
        mapping: dict[int, int] = {}
        used: set[int] = set()
        for i, tok in enumerate(src_vocab):
            j = dst_index.get(normalize(tok))
            if j is not None and j not in used:
                mapping[i] = j
                used.add(j)
        return cls(mapping, src_vocab, dst_vocab, unk_dst_id)

    @property
    def coverage(self) -> float:
        return len(self.mapping) / max(1, len(self.src_vocab))

    def align_ids(self, ids) -> list[int]:
        return [self.mapping.get(int(i), self.unk_dst_id) for i in ids]

    def align_batch(self, batches) -> list[list[int]]:
        return [self.align_ids(ids) for ids in batches]

    # ----------------------------- сериализация ------------------------ #
    def to_dict(self) -> dict:
        import hashlib

        src_h = hashlib.sha256(json.dumps(self.src_vocab, ensure_ascii=False).encode()).hexdigest()
        dst_h = hashlib.sha256(json.dumps(self.dst_vocab, ensure_ascii=False).encode()).hexdigest()
        return {
            "version": 1,
            "src_vocab_hash": "sha256:" + src_h,
            "dst_vocab_hash": "sha256:" + dst_h,
            "unk_dst_id": self.unk_dst_id,
            "coverage": round(self.coverage, 6),
            "mapping": {str(k): v for k, v in sorted(self.mapping.items())},
        }

    def save(self, path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=1), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path) -> "TokenAligner":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("version") != 1:
            raise PackageError(f"неизвестная версия таблицы выравнивания: {data.get('version')}")
        aligner = cls({int(k): int(v) for k, v in data["mapping"].items()}, [], [], data["unk_dst_id"])
        aligner._src_hash = data.get("src_vocab_hash")
        aligner._dst_hash = data.get("dst_vocab_hash")
        return aligner
