"""Regression: a REUSED audit path must never SILENTLY fork the on-disk hash chain.

Antifragile hardening for ~/keel_bugs.log ops #2 (probe-confirmed 2026-07-16). Root cause:
``Kernel.__init__`` builds a FRESH ``AuditChain`` (tail_hash = 64 zeros) and never loads the
on-disk tail, so a second ``keel run`` to the same ``--audit`` file appended a record with
``prev_hash=0`` AFTER a line whose ``record_hash != 0`` — a silent on-disk FORK. The second run
exited 0 (looked fine); the break only surfaced LATER at ``keel verify`` as ``verified=False``,
INDISTINGUISHABLE from a real tamper attack. A benign operational reuse thus forged the exact
signal a security kernel reserves for tampering, degrading the tamper-evidence channel.

Fix (fail-closed at the construction chokepoint, NOT in AuditChain — whose fresh-construct /
explicit-``load()`` contract is load-bearing elsewhere): ``Kernel(on_existing_audit=...)`` defaults
to ``'error'`` (refuse a pre-existing non-empty file; write nothing) with one safe opt-in,
``'continue'`` (load + verify + re-mirror Merkle, then genuinely extend; fail closed if the existing
chain does not verify). There is deliberately NO ``'overwrite'`` — a security kernel ships no native
verb to obliterate its own audit history. Heterogeneity design triangle (Grok + Gemini) converged on
refuse-by-default; the surface (reject ``overwrite``) + Merkle-re-mirror-on-continue were adjudicated
from their split. These tests pin every arm so the silent fork can never silently return.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from keel.cli import main
from keel.kernel import AuditChain, AuditChainExistsError, Kernel


def _record_run(kernel: Kernel, tag: str, n: int = 3) -> None:
    """Append n well-formed records through the kernel (persists to disk)."""
    for i in range(n):
        kernel.record(episode_id=f"ep-{tag}", actor="C", action=f"{tag}_{i}", payload={"i": i})


def _disk_records(path: Path):
    """Read the on-disk chain (AuditChain constructs FRESH; load() reads from disk)."""
    c = AuditChain(path)
    verified = c.load()
    return c.records(), verified


# --- Kernel-level (library) arm ------------------------------------------------------------------

def test_reused_nonempty_audit_refuses_by_default(tmp_path: Path):
    """A 2nd Kernel over an existing non-empty audit file refuses — and writes nothing to the AUDIT
    FILE, so it stays byte-intact and still verifies (the benign reuse no longer forges
    verified=False). (The refused construction does still eagerly create the ``<audit>.lock`` sidecar
    + mkdir the parent — a disclosed side effect; only the audit file's bytes are asserted here.)

    This is the SEQUENTIAL reuse arm (a PRIOR run finished — ``k1.close()`` releases its advisory
    write lock — and a LATER run reuses the file it left). The CONCURRENT arm (a still-live writer)
    is refused separately by the flock (see test_audit_write_lock.py)."""
    audit = tmp_path / "a.jsonl"
    k1 = Kernel(audit_path=audit)
    _record_run(k1, "one")
    before = audit.read_bytes()
    k1.close()  # prior run finished -> release the write lock, so this tests the reconcile gate

    with pytest.raises(AuditChainExistsError) as ei:
        Kernel(audit_path=audit)  # default on_existing_audit='error'
    assert "refusing to reuse" in str(ei.value)

    # The refused kernel must not have touched the file (no fork, no partial append).
    assert audit.read_bytes() == before
    assert AuditChain(audit).load() is True  # still a clean, verifying chain


def test_reused_audit_continue_extends_without_fork(tmp_path: Path):
    """on_existing_audit='continue' loads + extends the SAME chain (no prev_hash=0 fork), and the
    in-process Merkle log is re-mirrored to cover the full on-disk chain (tree_head.size == total)."""
    audit = tmp_path / "a.jsonl"
    k1 = Kernel(audit_path=audit)
    _record_run(k1, "one", n=3)
    recs1, _ = _disk_records(audit)
    n1 = len(recs1)
    assert n1 == 3
    k1.close()  # prior run finished -> release its write lock before the resuming run reopens the path

    k2 = Kernel(audit_path=audit, on_existing_audit="continue")
    # Merkle re-mirror: the resumed kernel's transparency log already covers the loaded prefix,
    # BEFORE any new append (else tree_head would disagree with `keel anchor`'s disk rebuild).
    assert k2.tree_head().size == n1
    _record_run(k2, "two", n=2)

    recs2, verified = _disk_records(audit)
    assert verified is True, "continued chain must verify — no fork"
    assert len(recs2) == n1 + 2
    assert k2.tree_head().size == n1 + 2  # merkle now spans loaded + new records


def test_continue_refuses_unverifiable_chain(tmp_path: Path):
    """continue never appends onto a corrupt/forked base — it fails closed instead."""
    audit = tmp_path / "a.jsonl"
    k0 = Kernel(audit_path=audit)
    _record_run(k0, "one", n=3)
    k0.close()  # release the write lock (a bare temporary would be pinned by the kill-enforcer cycle)
    # Corrupt the middle record's payload without re-chaining -> chain no longer verifies.
    lines = audit.read_text().splitlines()
    lines[1] = lines[1].replace('"one_1"', '"tampered"')
    audit.write_text("\n".join(lines) + "\n")

    with pytest.raises(AuditChainExistsError) as ei:
        Kernel(audit_path=audit, on_existing_audit="continue")
    assert "does not verify" in str(ei.value)


def test_fresh_and_empty_paths_proceed(tmp_path: Path):
    """A missing path, or an empty (size-0) placeholder, is 'fresh' — construction proceeds."""
    missing = tmp_path / "missing.jsonl"
    Kernel(audit_path=missing)  # no raise

    empty = tmp_path / "empty.jsonl"
    empty.touch()  # size 0
    Kernel(audit_path=empty)  # no raise
    # And it can then be written normally.
    _record_run(Kernel(audit_path=tmp_path / "fresh.jsonl"), "ok", n=1)


def test_whitespace_only_file_is_preexisting_not_fresh(tmp_path: Path):
    """A whitespace-only file has st_size>0 but ``load()`` skips its blank lines to a 0-record
    chain. The gate is a cheap SIZE check (NOT a parse), so it treats those bytes as PRE-EXISTING
    content, not fresh: 'error' (default) refuses it (fail-closed on any bytes at the path), while
    'continue' load()s it as an empty verifying chain and extends cleanly.

    Pins the docstring<->code coupling the verify triangle (Grok + Gemini, convergent + a local
    probe) KILLed: the docstring had claimed whitespace-only was 'treated as FRESH (proceed)', but
    the ``st_size > 0`` gate refuses it. test_fresh_and_empty_paths_proceed covers only the size-0
    case, so this false claim was previously unpinned."""
    ws = tmp_path / "ws.jsonl"
    ws.write_text("\n\n")  # st_size = 2, but zero records once blank lines are skipped
    assert ws.stat().st_size > 0
    assert AuditChain(ws).load() is True and len(AuditChain(ws).records()) == 0

    # 'error' (default) refuses ANY bytes at the path — whitespace is NOT treated as fresh.
    with pytest.raises(AuditChainExistsError):
        Kernel(audit_path=ws)

    # 'continue' treats the blank lines as an empty chain and extends cleanly (verifies, no fork).
    k = Kernel(audit_path=ws, on_existing_audit="continue")
    assert k.tree_head().size == 0  # empty prefix re-mirrored
    _record_run(k, "ok", n=2)
    recs, verified = _disk_records(ws)
    assert verified is True and len(recs) == 2


def test_overwrite_and_bogus_modes_rejected(tmp_path: Path):
    """No native log-obliteration verb: an unknown mode (incl. 'overwrite') raises ValueError,
    even on a fresh path — the invalid mode is caught before the file check."""
    for bad in ("overwrite", "append", "force", ""):
        with pytest.raises(ValueError) as ei:
            Kernel(audit_path=tmp_path / f"x-{bad or 'blank'}.jsonl", on_existing_audit=bad)
        assert "on_existing_audit" in str(ei.value)


# --- CLI arm -------------------------------------------------------------------------------------

def test_cli_run_refuses_reused_audit_and_keeps_it_verifiable(tmp_path: Path, capsys):
    """`keel run` twice to the same --audit: the 2nd REFUSES (exit 2, stderr, EMPTY stdout), and
    the file still `verify`s (exit 0) — the reused-path footgun no longer forges a tamper signal."""
    audit = tmp_path / "a.jsonl"
    assert main(["run", "--goal", "g1", "--audit", str(audit)]) == 0
    capsys.readouterr()

    rc2 = main(["run", "--goal", "g2", "--audit", str(audit)])
    cap = capsys.readouterr()
    assert rc2 == 2
    assert cap.out.strip() == "", "refused run must produce no stdout result"
    assert "refusing to reuse" in cap.err

    # The refused run wrote nothing -> the chain is still clean: `keel verify` is exit 0, verified=True.
    rc_v = main(["verify", "--audit", str(audit)])
    vout = capsys.readouterr().out
    assert rc_v == 0
    assert "verified=True" in vout


def test_cli_run_audit_mode_continue_extends(tmp_path: Path, capsys):
    """`keel run --audit-mode continue` on the 2nd run extends the chain; it still verifies."""
    audit = tmp_path / "a.jsonl"
    assert main(["run", "--goal", "g1", "--audit", str(audit)]) == 0
    capsys.readouterr()
    recs1, _ = _disk_records(audit)
    n1 = len(recs1)
    assert n1 > 0

    assert main(["run", "--goal", "g2", "--audit", str(audit), "--audit-mode", "continue"]) == 0
    capsys.readouterr()

    recs2, verified = _disk_records(audit)
    assert verified is True
    assert len(recs2) > n1
    assert main(["verify", "--audit", str(audit)]) == 0
    assert "verified=True" in capsys.readouterr().out
