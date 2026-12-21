"""Лицензионный аудит реестра экспертов: лицензия допускаема, LICENSE
непуст, CHECKSUMS сходятся. Используется в CI.

Использование: python scripts/check_licenses.py <registry_dir> [<registry_dir> …]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from uea.core import checksums as cs
from uea.core.manifest import DEFAULT_ALLOWED_LICENSES, normalize_license


def audit_registry(registry_dir: Path) -> list[str]:
    problems: list[str] = []
    index_path = registry_dir / "index.json"
    if not index_path.is_file():
        return [f"{registry_dir}: нет index.json"]
    index = json.loads(index_path.read_text(encoding="utf-8"))
    for entry in index.get("experts", []):
        eid = entry.get("expert_id", "<unknown>")
        path = Path(entry.get("path", ""))
        if not path.is_dir():
            problems.append(f"{eid}: пакет отсутствует ({path})")
            continue
        lic = normalize_license(str(entry.get("license", "")))
        if lic not in DEFAULT_ALLOWED_LICENSES:
            problems.append(f"{eid}: лицензия не допускается: {lic}")
        lic_file = path / "LICENSE"
        if not lic_file.is_file() or len(lic_file.read_text(encoding="utf-8").strip()) < 20:
            problems.append(f"{eid}: LICENSE отсутствует или пуст")
        for p in cs.verify_checksums(path):
            problems.append(f"{eid}: {p}")
        manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("license") != entry.get("license"):
            problems.append(f"{eid}: лицензия в index.json и manifest.json расходится")
    return problems


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__)
        return 2
    all_problems: list[str] = []
    for arg in argv[1:]:
        all_problems.extend(audit_registry(Path(arg)))
    if all_problems:
        print("ЛИЦЕНЗИОННЫЙ АУДИТ ПРОВАЛЕН:")
        for p in all_problems:
            print(f"  - {p}")
        return 1
    print("Лицензионный аудит пройден: все пакеты реестра чисты.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
