"""Slot Mapper: сопоставление слотов эксперта слотам хост-модели.

slot_mapping в манифесте задаёт шаблоны имён целевых модулей
(например ``host.layers.*.mlp.gate``); mapper разворачивает их в
конкретные имена модулей хоста.
"""

from __future__ import annotations

import fnmatch


def resolve_slots(patterns, host_modules) -> dict[str, list[str]]:
    """Развернуть шаблоны в конкретные имена модулей хоста.

    patterns — список/словарь шаблонов; host_modules — итерable имён
    модулей хоста. Возвращает {pattern: [имена]}. Шаблон без совпадений —
    ошибка (молчаливый пропуск слота недопустим).
    """
    if isinstance(patterns, dict):
        pat_list = list(patterns.keys())
    else:
        pat_list = list(patterns)
    names = sorted(host_modules)
    resolved: dict[str, list[str]] = {}
    for pattern in pat_list:
        matches = fnmatch.filter(names, pattern)
        if not matches:
            raise KeyError(f"шаблон слота не совпал ни с одним модулем хоста: {pattern}")
        resolved[pattern] = matches
    return resolved
