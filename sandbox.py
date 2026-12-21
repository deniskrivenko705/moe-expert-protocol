"""Политика безопасности пакета: пути, типы файлов, размеры, симлинки.

Пакет эксперта — это данные (веса, манифест, тесты), а не исполняемый код.
Произвольный код из пакета не запускается никогда; верификатор — внешний
зарегистрированный бэкенд.
"""

from __future__ import annotations

from pathlib import Path

CODE_EXTENSIONS = {
    ".py", ".pyc", ".pyo", ".so", ".dll", ".dylib", ".dyld",
    ".sh", ".bash", ".bat", ".cmd", ".exe", ".com", ".msi",
    ".bin", ".elf", ".pem", ".key",
}

# Обязательный набор файлов moe-expert/1.
REQUIRED_FILES = (
    "manifest.json",
    "weights.safetensors",
    "behavioral_passport.json",
    "LICENSE",
    "CHECKSUMS",
    "tests/domain_tests.jsonl",
    "tests/compatibility_tests.jsonl",
)

# Допустимые верхнеуровневые элементы (лишнее — предупреждение, не ошибка).
KNOWN_TOP_LEVEL = {
    "manifest.json", "weights.safetensors", "behavioral_passport.json",
    "LICENSE", "CHECKSUMS", "tests", "vocab.json", "alignments", "extensions",
}

MAX_WEIGHTS_BYTES = 8 * 1024**3      # 8 GiB
MAX_OTHER_FILE_BYTES = 64 * 1024**2  # 64 MiB
MAX_TOTAL_BYTES = 12 * 1024**3       # 12 GiB


def check_package(root: Path) -> tuple[list[str], list[str]]:
    """Проверить пакет на нарушения политики безопасности.

    Возвращает (errors, warnings).
    """
    root = Path(root)
    errors: list[str] = []
    warnings: list[str] = []
    if not root.is_dir():
        errors.append(f"пакет не является каталогом: {root}")
        return errors, warnings

    total = 0
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root).as_posix()
        if path.is_symlink():
            errors.append(f"симлинк запрещён: {rel}")
            continue
        if not path.is_file():
            continue
        if rel.startswith("/") or ".." in rel.split("/"):
            errors.append(f"небезопасный путь: {rel}")
            continue
        size = path.stat().st_size
        total += size
        limit = MAX_WEIGHTS_BYTES if rel == "weights.safetensors" else MAX_OTHER_FILE_BYTES
        if size > limit:
            errors.append(f"превышен лимит размера ({size} > {limit}): {rel}")
        if path.suffix.lower() in CODE_EXTENSIONS:
            errors.append(f"исполняемый/кодовый файл запрещён: {rel}")

    if total > MAX_TOTAL_BYTES:
        errors.append(f"превышен суммарный лимит размера пакета: {total} байт")

    for rel in REQUIRED_FILES:
        if not (root / rel).is_file():
            errors.append(f"обязательный файл отсутствует: {rel}")

    for entry in sorted(p.name for p in root.iterdir()):
        if entry not in KNOWN_TOP_LEVEL:
            warnings.append(f"неизвестный верхнеуровневый элемент: {entry}")

    return errors, warnings
