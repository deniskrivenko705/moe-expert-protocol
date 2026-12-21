"""Граф ошибок: телеметрия — не логи, а граф. Узлы — задачи и эксперты,
рёбра — причины (ошибка/fallback). Используется для замыкания контура
улучшения: слабые направления изолируются, сильные усиливаются.
"""

from __future__ import annotations

from collections import Counter


class ErrorGraph:
    def __init__(self):
        self._nodes: dict[str, dict] = {}
        self._edges: list[tuple[str, str, str]] = []

    def add_event(self, event: dict) -> None:
        task = str(event.get("task_id"))
        expert = event.get("expert_id") or "host"
        self._nodes.setdefault(task, {"type": "task"})
        self._nodes.setdefault(expert, {"type": "expert"})
        error = event.get("error")
        if error or event.get("fallback"):
            self._edges.append((task, expert, str(error or "fallback")))

    @classmethod
    def from_events(cls, events: list[dict]) -> "ErrorGraph":
        g = cls()
        for e in events:
            g.add_event(e)
        return g

    def _has_cycle(self) -> bool:
        adj: dict[str, list[str]] = {}
        for src, dst, _ in self._edges:
            adj.setdefault(src, []).append(dst)
        WHITE, GRAY, BLACK = 0, 1, 2
        color = {n: WHITE for n in self._nodes}
        for start in list(adj):
            if color.get(start, WHITE) != WHITE:
                continue
            stack = [(start, iter(adj.get(start, ())))]
            color[start] = GRAY
            while stack:
                node, it = stack[-1]
                advanced = False
                for nxt in it:
                    c = color.get(nxt, WHITE)
                    if c == GRAY:
                        return True
                    if c == WHITE:
                        color[nxt] = GRAY
                        stack.append((nxt, iter(adj.get(nxt, ()))))
                        advanced = True
                        break
                if not advanced:
                    color[node] = BLACK
                    stack.pop()
        return False

    def summary(self) -> dict:
        counts = Counter(label for _, _, label in self._edges)
        return {
            "nodes": len(self._nodes),
            "edges": len(self._edges),
            "top_causes": [{"cause": k, "count": v} for k, v in counts.most_common(5)],
            "has_cycles": self._has_cycle(),
        }

    def to_dict(self) -> dict:
        return {
            "nodes": {k: v for k, v in self._nodes.items()},
            "edges": [{"src": s, "dst": d, "cause": c} for s, d, c in self._edges],
        }
