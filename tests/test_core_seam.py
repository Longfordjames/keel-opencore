"""Seam guard for the extracted keel-core distribution.

These run inside the extracted tree (PYTHONPATH = the extracted dir). They prove
the published artifact is core-only: the open `keel` package imports fine, the CLI
entry point resolves, and the closed `keel.pro` package is genuinely ABSENT.
"""
import importlib

import pytest


def test_keel_core_imports_without_pro():
    keel = importlib.import_module("keel")
    assert hasattr(keel, "Kernel")
    assert hasattr(keel, "AuditChain")


def test_cli_entrypoint_resolves():
    cli = importlib.import_module("keel.cli")
    assert callable(cli.main)


def test_pro_is_absent():
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("keel.pro")
