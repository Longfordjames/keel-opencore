"""Public-API surface guards for the ``keel.workers`` package.

Regression + completeness guard for a real discoverability gap: two shipped, tested, concrete
worker adapters (``RoutingWorker``, ``ClaudeSubagentWorker``) were defined under
``keel.workers.*`` but NOT re-exported from the package ``__init__`` — so the natural import a
user reaches for::

    from keel.workers import RoutingWorker

raised ``ImportError`` even though the class existed and passed its own tests.

The load-bearing test here is ``test_all_concrete_worker_adapters_are_exported``. Its
ENFORCEMENT is discovery-based, not a hard-coded list: it walks the ``keel.workers`` package,
finds every concrete ``WorkerAdapter`` subclass shipped there, and asserts each is exported.
That turns "someone added a worker to keel.workers but forgot to export it" from a silent,
ship-able gap into a failing test — a permanent regression guard, not a one-off patch of the
two currently-known classes. (A small sanity anchor separately asserts the walk found the
known workers, so a broken walk can't vacuously pass.)

SCOPE (disclosed, not overclaimed): this guards only the ``keel.workers`` package — the public
provider-pluggable execution layer. Concrete ``WorkerAdapter`` subclasses that live in OTHER
packages by design (``keel.pro.*`` provider adapters, ``keel.sandbox.IsolatedWorker``,
``keel.resilience.RetryingWorker``) are intentionally out of scope and are NOT required to
appear in ``keel.workers.__all__``.
"""

from __future__ import annotations

import importlib
import inspect
import pkgutil

import keel.workers as workers_pkg
from keel.workers.base import WorkerAdapter


def _concrete_worker_adapters_in_package() -> dict[str, type]:
    """Discover every concrete, public WorkerAdapter subclass DEFINED in the keel.workers package.

    Recursively walks the package's own modules (``walk_packages`` — covers any future nested
    submodule, not just the current flat layout) and keeps classes that are
    (a) a strict subclass of WorkerAdapter, (b) defined in the module being inspected
    (``__module__`` match — so a re-imported name like WorkerAdapter itself is not
    double-counted), (c) not abstract (a concrete, instantiable worker), and (d) public by the
    standard underscore convention (neither the class name nor any segment of its module path
    below ``keel.workers`` is ``_``-prefixed — an intentional private helper worker, including
    one under a private sub-package, is not forced onto the public surface).
    """
    found: dict[str, type] = {}

    def _reraise(name: str) -> None:  # a submodule that fails to import must surface, not vanish
        raise ImportError(f"failed to import {name} while walking keel.workers")

    for mod_info in pkgutil.walk_packages(
        workers_pkg.__path__, prefix=f"{workers_pkg.__name__}.", onerror=_reraise
    ):
        # Skip private modules AND anything under a private sub-package: check every path
        # segment below keel.workers (walk_packages recurses into `_`-prefixed packages, so a
        # leaf-only check would still pull in keel.workers._internal.impl).
        suffix = mod_info.name[len(workers_pkg.__name__) + 1:]
        if any(part.startswith("_") for part in suffix.split(".")):
            continue
        module = importlib.import_module(mod_info.name)
        for _name, obj in inspect.getmembers(module, inspect.isclass):
            if (
                issubclass(obj, WorkerAdapter)
                and obj is not WorkerAdapter
                and obj.__module__ == module.__name__
                and not inspect.isabstract(obj)
                and not obj.__name__.startswith("_")
            ):
                found[obj.__name__] = obj
    return found


def test_routing_worker_importable_from_package():
    """The natural `from keel.workers import RoutingWorker` must succeed (the discoverability bug)."""
    from keel.workers import RoutingWorker  # must not raise ImportError

    from keel.workers.routing_worker import RoutingWorker as _Canonical

    assert RoutingWorker is _Canonical


def test_claude_subagent_worker_importable_from_package():
    """The Claude backend is a public worker — importable from the package top level."""
    from keel.workers import ClaudeSubagentWorker  # must not raise ImportError

    from keel.workers.claude_subagent import (
        ClaudeSubagentWorker as _Canonical,
    )

    assert ClaudeSubagentWorker is _Canonical


def test_known_workers_listed_in_all():
    """The four currently-shipped keel.workers adapters are all named in __all__."""
    for name in ("StubWorker", "LocalCommandWorker", "RoutingWorker", "ClaudeSubagentWorker"):
        assert name in workers_pkg.__all__, f"{name} missing from keel.workers.__all__"


def test_all_names_resolve_as_attributes():
    """Every name promised in __all__ actually resolves (no dangling / typo exports).

    This checks the reverse direction from the completeness invariant: __all__ -> resolvable.
    """
    for name in workers_pkg.__all__:
        assert hasattr(workers_pkg, name), f"__all__ names '{name}' but it does not resolve"


def test_all_concrete_worker_adapters_are_exported():
    """COMPLETENESS INVARIANT — every concrete worker shipped in keel.workers is exported.

    Discovers the worker classes (see `_concrete_worker_adapters_in_package`) rather than
    hard-coding them, so a future public worker added to keel.workers that someone forgets to
    export fails HERE instead of silently shipping an unimportable feature — the same class of
    gap as the original RoutingWorker/ClaudeSubagentWorker miss. Scope is the keel.workers
    package only (see module docstring); other-package workers are intentionally excluded.
    """
    concrete = _concrete_worker_adapters_in_package()
    # sanity anchor: discovery actually found the known workers (guards a broken/empty walk from
    # vacuously passing). This is a meta-guard on the walk, NOT the enforcement mechanism.
    assert {"StubWorker", "LocalCommandWorker", "RoutingWorker", "ClaudeSubagentWorker"} <= set(
        concrete
    ), f"discovery walk failed to find the known workers; found={sorted(concrete)}"

    for cls_name, cls in sorted(concrete.items()):
        assert cls_name in workers_pkg.__all__, (
            f"{cls_name} is a concrete WorkerAdapter shipped in {cls.__module__} but is NOT in "
            f"keel.workers.__all__ — export it in keel/workers/__init__.py"
        )
        assert getattr(workers_pkg, cls_name, None) is cls, (
            f"keel.workers.{cls_name} does not resolve to {cls.__module__}.{cls_name}"
        )
