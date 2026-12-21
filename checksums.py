"""Контрольные суммы артефактов пакета (файл CHECKSUMS, формат sha256sum)."""

from __future__ import annotations

import hashlib
from pathlib import Path

from uea.errors import ChecksumError

CHECKSUMS_NAME = "CHECKSUMS"


def sha256_file(path: Path) -> str:
    """SHA-256 содержимого файла (стриминговое чтение)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _iter_files(root: Path, skip: tuple[str, ...]):
    for path in sorted(root.rglob("*")):
        if path.is_file():
            rel = path.relative_to(root).as_posix()
            if rel not in skip and not any(rel.startswith(s) for s in skip):
                yield rel, path


def write_checksums(root: Path) -> Path:
    """Записать CHECKSUMS для всех файлов пакета (кроме самого CHECKSUMS)."""
    lines = []
    for rel, path in _iter_files(root, skip=(CHECKSUMS_NAME,)):
        lines.append(f"{sha256_file(path)}  {rel}")
    out = root / CHECKSUMS_NAME
    out.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return out


def parse_checksums(root: Path) -> dict[str, str]:
    """Разобрать CHECKSUMS: {relpath: sha256}."""
    cs = root / CHECKSUMS_NAME
    if not cs.is_file():
        raise ChecksumError(f"{CHECKSUMS_NAME} отсутствует в {root}")
    result = {}
    for lineno, line in enumerate(cs.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) != 2 or len(parts[0]) != 64:
            raise ChecksumError(f"{CHECKSUMS_NAME}: некорректная строка {lineno}")
        digest, rel = parts
        rel = rel.strip()
        if rel.startswith("/") or ".." in rel.split("/"):
            raise ChecksumError(f"{CHECKSUMS_NAME}: небезопасный путь '{rel}'")
        result[rel] = digest.lower()
    return result


def verify_checksums(root: Path) -> list[str]:
    """Проверить пакет; вернуть список проблем (пустой список = всё совпадает)."""
    expected = parse_checksums(root)
    problems: list[str] = []
    actual_files = {rel for rel, _ in _iter_files(root, skip=(CHECKSUMS_NAME,))}
    for rel, digest in sorted(expected.items()):
        path = root / rel
        if rel.startswith(CHECKSUMS_NAME):
            continue
        if not path.is_file():
            problems.append(f"файл из CHECKSUMS отсутствует: {rel}")
            continue
        actual = sha256_file(path)
        if actual != digest:
            problems.append(f"несовпадение sha256: {rel}")
    for rel in sorted(actual_files - set(expected)):
        problems.append(f"файл не учтён в CHECKSUMS: {rel}")
    return problems
