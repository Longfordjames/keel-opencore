"""Action-bound capability tokens — a token can authorize a SPECIFIC invocation.

Closes the honesty gap that a scope-only token let any action within scope proceed.
Backward-compatible: tokens with empty action/args_digest behave as before (scope-only).
"""

from __future__ import annotations

from keel.kernel import (
    ExecutionContext,
    Kernel,
    ManualClock,
    TokenAuthority,
    args_digest,
)
from keel.workers.base import Capability


def test_scope_only_token_still_unrestricted():
    auth = TokenAuthority(clock=ManualClock())
    tok = auth.issue(ExecutionContext("ep", "w", "src/**"))
    # no action binding -> any action/args consume succeeds
    assert auth.consume(tok.token_id, "src/**")
    assert auth.consume(tok.token_id, "src/**", action="anything")


def test_action_bound_token_requires_matching_action():
    auth = TokenAuthority(clock=ManualClock())
    tok = auth.issue(ExecutionContext("ep", "w", "src/**", action="write_file"))
    assert tok.action == "write_file"
    assert not auth.consume(tok.token_id, "src/**")                       # missing action
    assert not auth.consume(tok.token_id, "src/**", action="delete_file")  # wrong action
    assert auth.consume(tok.token_id, "src/**", action="write_file")       # correct action


def test_args_bound_token_requires_matching_digest():
    auth = TokenAuthority(clock=ManualClock())
    d = args_digest({"path": "src/x.py", "bytes": 10})
    tok = auth.issue(ExecutionContext("ep", "w", "src/**", action="write", args_digest=d))
    assert not auth.consume(tok.token_id, "src/**", action="write")                       # no args
    assert not auth.consume(tok.token_id, "src/**", action="write",
                            args_digest=args_digest({"path": "src/OTHER.py"}))            # wrong args
    assert auth.consume(tok.token_id, "src/**", action="write", args_digest=d)            # exact match


def test_validate_respects_binding():
    auth = TokenAuthority()
    tok = auth.issue(ExecutionContext("ep", "w", "s", action="run"))
    assert not auth.validate(tok.token_id, "s")
    assert auth.validate(tok.token_id, "s", action="run")


def test_binding_signature_is_covered():
    # forging the action on a bound token must fail the HMAC check
    auth = TokenAuthority(secret=b"k" * 32)
    tok = auth.issue(ExecutionContext("ep", "w", "s", action="read"))
    tok.action = "write"          # tamper the bound action without re-signing
    assert not auth.validate(tok.token_id, "s", action="write")


def test_kernel_and_capability_thread_action_through():
    k = Kernel(clock=ManualClock())
    d = args_digest({"file": "a.py"})
    tok = k.authorize(ExecutionContext("ep", "w", "src/**", action="write", args_digest=d))
    assert tok is not None
    cap = Capability(k, tok, "src/**")
    assert not cap.spend()                                      # no action -> refused
    assert not cap.spend(action="write")                       # missing args -> refused
    assert cap.spend(action="write", args_digest=d)            # full match -> ok
    assert k.verify()
