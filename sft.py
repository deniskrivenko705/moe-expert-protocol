"""Чтение/запись весов в формате safetensors.

Используется официальный пакет ``safetensors`` при наличии; иначе —
встроенная минимальная реализация того же формата (8-байтовый заголовок
длины + JSON-заголовок + непрерывный буфер), совместимая с эталонной.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

try:  # pragma: no cover — зависит от окружения
    from safetensors.numpy import load_file as _official_load
    from safetensors.numpy import save_file as _official_save

    _HAS_SAFETENSORS = True
except Exception:  # noqa: BLE001
    _HAS_SAFETENSORS = False

_TO_ST_DTYPE = {
    "<f8": "F64", "<f4": "F32", "<f2": "F16",
    "<i8": "I64", "<i4": "I32", "<i2": "I16",
}
_FROM_ST_DTYPE = {v: k for k, v in _TO_ST_DTYPE.items()}


def save(path, tensors: dict[str, np.ndarray]) -> None:
    """Сохранить словарь тензоров в safetensors."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    prepared = {k: np.ascontiguousarray(v) for k, v in tensors.items()}
    if _HAS_SAFETENSORS:
        _official_save(prepared, str(path))
        return
    header: dict = {}
    buffer = bytearray()
    for name, arr in prepared.items():
        dt = arr.dtype.str
        if dt not in _TO_ST_DTYPE:
            raise ValueError(f"неподдерживаемый dtype {arr.dtype} для тензора {name}")
        start = len(buffer)
        buffer += arr.tobytes(order="C")
        header[name] = {
            "dtype": _TO_ST_DTYPE[dt],
            "shape": list(arr.shape),
            "data_offsets": [start, len(buffer)],
        }
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        f.write(bytes(buffer))


def load(path) -> dict[str, np.ndarray]:
    """Загрузить safetensors в словарь numpy-тензоров."""
    path = Path(path)
    if _HAS_SAFETENSORS:
        return _official_load(str(path))
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n).decode("utf-8"))
        buffer = f.read()
    tensors: dict[str, np.ndarray] = {}
    for name, spec in header.items():
        if name == "__metadata__":
            continue
        dtype = np.dtype(_FROM_ST_DTYPE[spec["dtype"]])
        start, end = spec["data_offsets"]
        arr = np.frombuffer(buffer[start:end], dtype=dtype).copy()
        tensors[name] = arr.reshape(spec["shape"]) if spec["shape"] else arr.reshape(())
    return tensors
