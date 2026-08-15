"""Task DAG + validation + topological wave scheduling.

Generalized from rsi-harness/lib/dag_plan.sh + dag_validate.py: tasks form a DAG by
`deps`; the scheduler runs them in waves of independent tasks. We also check scope
disjointness within a wave so parallel workers don't write the same paths.
"""

from __future__ import annotations

from keel.kernel.policy import _normalize_resource
from keel.workers.base import TaskSpec


class DAGError(ValueError):
    pass


class DAG:
    def __init__(self, tasks: list[TaskSpec]) -> None:
        self.tasks = tasks
        self._by_id = {t.task_id: t for t in tasks}

    def validate(self) -> None:
        if len(self._by_id) != len(self.tasks):
            raise DAGError("duplicate task_id")
        for t in self.tasks:
            for d in t.deps:
                if d not in self._by_id:
                    raise DAGError(f"task '{t.task_id}' depends on unknown '{d}'")
                if d == t.task_id:
                    raise DAGError(f"task '{t.task_id}' depends on itself")
        self._detect_cycle()

    def _detect_cycle(self) -> None:
        # iterative DFS (an explicit stack, not recursion) so a deep dependency chain cannot
        # raise RecursionError past sys.getrecursionlimit().
        WHITE, GRAY, BLACK = 0, 1, 2
        color = {t.task_id: WHITE for t in self.tasks}
        for start in self.tasks:
            if color[start.task_id] != WHITE:
                continue
            color[start.task_id] = GRAY
            stack = [(start.task_id, iter(self._by_id[start.task_id].deps))]
            while stack:
                tid, deps = stack[-1]
                advanced = False
                for d in deps:
                    if color[d] == GRAY:
                        raise DAGError(f"cycle through '{d}'")
                    if color[d] == WHITE:
                        color[d] = GRAY
                        stack.append((d, iter(self._by_id[d].deps)))
                        advanced = True
                        break
                if not advanced:
                    color[tid] = BLACK
                    stack.pop()

    def waves(self) -> list[list[TaskSpec]]:
        """Return tasks grouped into dependency waves (each wave is parallel-safe by deps)."""
        self.validate()
        done: set[str] = set()
        waves: list[list[TaskSpec]] = []
        remaining = list(self.tasks)
        while remaining:
            ready = [t for t in remaining if all(d in done for d in t.deps)]
            if not ready:
                raise DAGError("unresolvable dependencies (cycle?)")
            waves.append(ready)
            done.update(t.task_id for t in ready)
            remaining = [t for t in remaining if t.task_id not in done]
        return waves

    @staticmethod
    def scope_conflicts(tasks: list[TaskSpec]) -> list[tuple[str, str]]:
        """Pairs of tasks in a wave whose scopes are prefix-overlapping (write hazard)."""
        conflicts = []
        for i in range(len(tasks)):
            for j in range(i + 1, len(tasks)):
                a, b = tasks[i].scope, tasks[j].scope
                if _prefix_overlap(a, b):
                    conflicts.append((tasks[i].task_id, tasks[j].task_id))
        return conflicts


def _prefix_overlap(a: str, b: str) -> bool:
    # Same canonicalization GateChain / _scope_within use. Without it, equivalent
    # spellings (`src/data` vs `src/./data` vs `src/foo/../data`) look disjoint and
    # the scheduler's sequential fallback never fires — two workers then write the
    # same paths concurrently, which this module's docstring forbids.
    a0 = _normalize_resource(a).split("*", 1)[0].rstrip("/")
    b0 = _normalize_resource(b).split("*", 1)[0].rstrip("/")
    if a0 == b0:
        return True
    return a0.startswith(b0 + "/") or b0.startswith(a0 + "/")
