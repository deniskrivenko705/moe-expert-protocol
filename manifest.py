"""Манифест и поведенческий паспорт: загрузка и валидация по JSON Schema."""

from __future__ import annotations

import json
from pathlib import Path

from jsonschema import Draft7Validator

from uea.errors import SchemaError

SCHEMAS_DIR = Path(__file__).resolve().parent.parent / "schemas"
MANIFEST_FORMAT = "moe-expert/1"

# Лицензии, допускаемые установщиком по умолчанию (расширяется через параметры).
DEFAULT_ALLOWED_LICENSES = {
    "MIT",
    "Apache-2.0",
    "BSD-2-Clause",
    "BSD-3-Clause",
    "CC-BY-4.0",
    "CC-BY-SA-4.0",
    "OpenRAIL-M",
}

_LICENSE_ALIASES = {
    "mit": "MIT",
    "apache2": "Apache-2.0",
    "apache-2": "Apache-2.0",
    "apache 2.0": "Apache-2.0",
    "bsd-3": "BSD-3-Clause",
    "bsd-2": "BSD-2-Clause",
    "cc-by-4": "CC-BY-4.0",
}


def load_schema(name: str) -> dict:
    path = SCHEMAS_DIR / f"{name}.schema.json"
    if not path.is_file():
        raise SchemaError(f"схема не найдена: {name}")
    return json.loads(path.read_text(encoding="utf-8"))


def schema_errors(obj, schema_name: str) -> list[str]:
    """Список нарушений JSON Schema (пустой список = валидно)."""
    schema = load_schema(schema_name)
    validator = Draft7Validator(schema)
    out = []
    for err in sorted(validator.iter_errors(obj), key=lambda e: list(e.absolute_path)):
        where = "/".join(str(p) for p in err.absolute_path) or "<root>"
        out.append(f"{schema_name}[{where}]: {err.message}")
    return out


def _load_json(path: Path) -> dict:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise SchemaError(f"{path}: некорректный JSON ({e})") from e


def load_manifest(path) -> dict:
    """Загрузить manifest.json с проверкой по схеме."""
    manifest = _load_json(Path(path))
    errs = schema_errors(manifest, "manifest")
    if errs:
        raise SchemaError("manifest.json не прошёл схему: " + "; ".join(errs[:5]))
    return manifest


def load_passport(path) -> dict:
    """Загрузить behavioral_passport.json с проверкой по схеме."""
    passport = _load_json(Path(path))
    errs = schema_errors(passport, "behavioral_passport")
    if errs:
        raise SchemaError("behavioral_passport.json не прошёл схему: " + "; ".join(errs[:5]))
    return passport


def normalize_license(value: str) -> str:
    v = (value or "").strip()
    return _LICENSE_ALIASES.get(v.lower(), v)


def license_allowed(value: str, allowed=None) -> bool:
    allowed = DEFAULT_ALLOWED_LICENSES if allowed is None else allowed
    return normalize_license(value) in allowed
