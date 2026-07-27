"""Isolate this extracted keel-core tree from any editable install on sys.path."""
import sys


def _is_editable_finder(finder) -> bool:
    mod = getattr(finder, "__module__", "") or ""
    name = getattr(finder, "__name__", "") or ""
    return "__editable__" in mod or "__editable__" in name


sys.meta_path[:] = [f for f in sys.meta_path if not _is_editable_finder(f)]
