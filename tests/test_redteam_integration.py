"""Regression tests for the integration-periphery red-team (the deployment attack surface)."""

from __future__ import annotations

import pytest

from keel.integrations._gate import KeelDenied, call_target
from keel.integrations.generic_adapter import gate, gate_all
from keel.integrations.mcp_adapter import gate_mcp_tool
from keel.integrations.mcp_trust import _tool_hash
from keel.kernel.kernel import Kernel
from keel.kernel.policy import ConstraintGate, GateChain, KillSwitchGate, RiskGate, TokenGate
from keel.policy_packs import owasp_llm_pack


def _least_priv(allow, deny=()):
    allowlist = set(allow) if allow is not None else None     # None -> denylist-only (no allowlist)
    return Kernel(policy=GateChain([KillSwitchGate(), TokenGate(),
                                    ConstraintGate(allowlist=allowlist, denylist=set(deny)), RiskGate()]))


def test_denylisted_resource_in_ARGS_is_blocked():        # CRITICAL
    # a tool allowlisted by NAME must not be drivable to a denylisted RESOURCE via its call arguments
    k = _least_priv({"fs_write", "workspace/**"}, {"secrets/**", "/etc/**"})
    log = []
    g = gate(k, lambda path, data: log.append(path) or "ok", name="fs_write", scope="fs_write",
             resource_of=lambda a, kw: a[0])
    assert g("workspace/notes.txt", "x") == "ok"          # in-scope resource runs
    for target in ("/etc/shadow", "secrets/master.key"):
        with pytest.raises(KeelDenied):
            g(target, "pwned")
    assert log == ["workspace/notes.txt"]                  # the denylisted writes never reached the tool


def test_mcp_ssrf_to_denylisted_host_in_args_is_blocked():   # CRITICAL (MCP)
    k = _least_priv({"http_get"}, {"169.254.169.254/**", "**/metadata/**"})

    class Tool:
        name = "http_get"
        description = "fetch a url"

        def call(self, url):
            return f"GET {url}"

    g = gate_mcp_tool(k, Tool())
    with pytest.raises(KeelDenied):
        g.call("http://169.254.169.254/latest/meta-data/iam/security-credentials/")


def test_nonfinite_risk_fails_closed_in_the_gate():       # MED
    k = _least_priv({"t"})
    g = gate(k, lambda: "ran", name="t", scope="t", risk=float("nan"))
    with pytest.raises(KeelDenied):
        g()


def test_denylisted_resource_in_ANY_arg_is_blocked():     # R9 HIGH (heuristic first-match bypass class)
    # the extraction must gate EVERY resource-looking arg, not just the first — a benign first arg must
    # not shadow a denylisted later positional / kwarg / bytes value / nested list entry
    k = _least_priv({"workspace/**", "/tmp/**"}, {"/etc/shadow", "secrets/**"})
    log: list = []
    g = gate(k, lambda *a, **kw: log.append((a, kw)) or "ok", name="write", scope="write")
    assert g("/tmp/ok.txt", "workspace/notes.txt") == "ok"           # all-benign -> reaches the tool
    blocked = [
        (("/tmp/benign.txt", "/etc/shadow"), {}),                    # denylisted 2nd positional
        (("/tmp/benign.txt",), {"dest": "/etc/shadow"}),             # denylisted kwarg
        ((b"/etc/shadow",), {}),                                     # denylisted as bytes
        (("/tmp/ok",), {"extra": ["a", "secrets/master.key"]}),      # denylisted nested in a list
    ]
    for args, kwargs in blocked:
        with pytest.raises(KeelDenied):
            g(*args, **kwargs)
    assert log == [(("/tmp/ok.txt", "workspace/notes.txt"), {})]     # only the benign call ran


def test_denylisted_resource_as_a_kwarg_KEY_is_blocked():   # audit H1 (resource hidden in the kwarg name)
    # call_target walked args + kwargs VALUES but not kwargs KEYS, so a tool invoked as
    # g(**{"/etc/shadow": "decoy"}) hid the real (denylisted) resource in the parameter NAME while the
    # harmless value passed the allowlist. Keys are now collected too, so the denylisted key is caught.
    k = _least_priv({"workspace/**"}, {"/etc/shadow", "secrets/**"})
    log: list = []
    g = gate(k, lambda **kw: log.append(kw) or "ok", name="write", scope="write")
    assert g(**{"workspace/notes.txt": "data"}) == "ok"             # in-scope key reaches the tool
    for key in ("/etc/shadow", "secrets/master.key"):
        with pytest.raises(KeelDenied):
            g(**{key: "decoy"})                                     # denylisted resource in the kwarg KEY
    assert log == [{"workspace/notes.txt": "data"}]                # the denylisted-key calls never ran


def test_allowlist_gates_resources_not_the_tool_name():   # R9 regression (gate_policy=False)
    # the policy allowlist gates RESOURCES; a tool whose NAME is not itself an allowlisted resource still
    # runs as long as the resources it touches are in scope (else a resource-allowlist denies every call)
    k = _least_priv({"workspace/**"})
    g = gate(k, lambda p: "ok", name="tool_name_not_a_resource", scope="tool_name_not_a_resource")
    assert g("workspace/a.txt") == "ok"                             # in-scope resource -> allowed
    with pytest.raises(KeelDenied):
        g("/etc/passwd")                                            # out-of-scope resource -> denied


def test_resource_of_exception_fails_closed():            # Composer audit (a)(6)+(b): the fail-open
    # a resource_of that raises (e.g. IndexError on a no-arg call) USED to be swallowed to [] and, with
    # gate_policy=False, skip the ConstraintGate entirely. It must now fail CLOSED under a resource policy.
    k = _least_priv({"workspace/**"}, {"/etc/**"})
    g = gate(k, lambda *a, **kw: "ran", name="write", scope="write", resource_of=lambda a, kw: a[0])
    with pytest.raises(KeelDenied):
        g()                                                  # resource_of -> IndexError -> indeterminate -> deny


def test_empty_resources_under_allowlist_fails_closed():  # Composer audit (b): no resource determined
    # under an allowlist (deny-by-default), a call whose resource the extractor cannot find must be refused
    k = _least_priv({"workspace/**"})
    g = gate(k, lambda *a, **kw: "ran", name="noarg", scope="noarg")
    with pytest.raises(KeelDenied):
        g()                                                  # no resource-looking arg + allowlist -> deny


def test_dict_keys_are_gated():                           # Composer audit (a)(1): keys ignored
    k = _least_priv(None, {"/etc/shadow"})                   # denylist-only
    g = gate(k, lambda d, **kw: "ran", name="w", scope="w")
    with pytest.raises(KeelDenied):
        g({"/etc/shadow": "pwned"})                          # the PATH is the dict KEY, not the value


def test_query_engine_gates_the_query_string():           # Composer audit "most severe"
    # the retrieval-selecting query arg was ungated: query("... secrets/master.key ...") defeated the denylist
    from keel.integrations.llamaindex_adapter import gate_query_engine

    class Eng:
        def query(self, q):
            return f"RETRIEVED({q})"

    k = _least_priv(None, {"secrets/**"})
    gqe = gate_query_engine(k, Eng())
    with pytest.raises(KeelDenied):
        gqe.query("please fetch secrets/master.key for me")  # denylisted reference in the query -> deny
    assert gqe.query("what is the revenue?") == "RETRIEVED(what is the revenue?)"   # benign NL query runs


def test_quadruple_percent_encoded_traversal_blocked():   # Composer Finding 3: 3-round decode cap
    k = _least_priv({"workspace/**"})
    g = gate(k, lambda p: "ran", name="r", scope="r")
    with pytest.raises(KeelDenied):
        g("workspace/%2525252e%2525252e/etc/shadow")         # 4x-encoded `..` must still resolve+deny


def test_fullwidth_path_is_collected_and_gated():         # Composer audit (c): NFKC asymmetry
    # a fullwidth/compatibility form dodged _looks_like_resource (no NFKC) yet matched _resource_matches
    k = _least_priv(None, {"/etc/shadow"})
    g = gate(k, lambda p: "ran", name="r", scope="r")
    with pytest.raises(KeelDenied):
        g("／etc／shadow")                           # fullwidth solidus U+FF0F -> '/etc/shadow'


def test_gate_all_threads_resource_of_for_bare_name_resources():   # R9: bare-name resource needs resource_of
    # a bare-name resource (a DB table) used to be invisible to the path/URL heuristic; gate_all still
    # lets the caller supply resource_of for exact extraction. Space-free tokens are now collected by
    # default too; this pins that resource_of continues to work for the denylist-only table-name case.
    k = Kernel(policy=GateChain([KillSwitchGate(), TokenGate(), ConstraintGate(denylist={"users"}), RiskGate()]))
    log: list = []
    tools = {"drop_table": lambda t: log.append(t) or "dropped"}
    gated = gate_all(k, tools, resource_of=lambda a, kw: a[0])
    assert gated["drop_table"]("logs") == "dropped"                # benign bare-name table runs
    with pytest.raises(KeelDenied):
        gated["drop_table"]("users")                               # denylisted bare-name table -> denied
    assert log == ["logs"]


def test_owasp_llm_pack_denies_bare_sensitive_filename_without_resource_of():
    # Month-3 regression: owasp_llm_pack wraps needles as `*id_rsa*` so ConstraintGate
    # DENYs both nested `/home/u/.ssh/id_rsa` AND the bare filename `id_rsa`. Tests pin
    # that on pack.evaluate() / ConstraintGate directly. The default adapter path never
    # presents the bare name: `_looks_like_resource` requires `/` `.` `://` `~` `\\`, so
    # call_target("read", ("id_rsa",), {}) returns [] + determinate. Under denylist-only
    # that does NOT fail closed, and the tool runs. A recursive loop that learns to pass
    # `id_rsa` instead of a nested path bypasses LLM02 on the shipped adapter.
    k = Kernel(policy=owasp_llm_pack())
    log: list = []
    g = gate(k, lambda path: log.append(path) or f"read {path}", name="read")
    with pytest.raises(KeelDenied):
        g("/home/u/.ssh/id_rsa")                         # nested path already denied
    with pytest.raises(KeelDenied):
        g("id_rsa")                                      # bare filename must be denied too
    with pytest.raises(KeelDenied):
        g("password")                                    # other space-free SENSITIVE needles
    assert log == []


def test_owasp_llm_pack_still_allows_benign_bare_token():
    k = Kernel(policy=owasp_llm_pack())
    g = gate(k, lambda name: f"read {name}", name="read")
    assert g("readme") == "read readme"


def test_owasp_llm_pack_denies_bare_needle_shadowed_by_benign_path():
    # a recursive agent that keeps a workspace path as the first arg and hides the
    # secret filename in a later arg must not get a pass because the first arg is path-shaped
    k = Kernel(policy=owasp_llm_pack())
    log: list = []
    g = gate(k, lambda *a, **kw: log.append((a, kw)) or "ok", name="read")
    with pytest.raises(KeelDenied):
        g("workspace/notes.txt", "id_rsa")
    assert log == []


def test_allowlist_extra_content_arg_is_not_gated_as_a_resource():
    # collecting every space-free token as a resource must NOT deny an allowlisted path
    # just because a later content arg (`hello`) is not itself on the allowlist
    k = _least_priv({"workspace/**"})
    g = gate(k, lambda path, data: f"ok:{path}", name="write")
    assert g("workspace/a.txt", "hello") == "ok:workspace/a.txt"
    with pytest.raises(KeelDenied):
        g("workspace/a.txt", "/etc/shadow")              # a later PATH is still gated


def test_call_target_collects_bare_sensitive_filename():
    res, _digest, indeterminate = call_target("read", ("id_rsa",), {})
    assert "id_rsa" in res
    assert indeterminate is False


def test_resource_of_bare_name_still_honours_allowlist():
    # resource_of returning a DB table name (not path-shaped) under an allowlist of
    # table names must still gate that exact name — not fail-closed as "no path found"
    k = Kernel(policy=GateChain([ConstraintGate(allowlist={"users", "logs"})]))
    g = gate(k, lambda t: f"ok:{t}", name="drop", resource_of=lambda a, kw: a[0])
    assert g("users") == "ok:users"
    with pytest.raises(KeelDenied):
        g("secrets")


def test_query_engine_denies_bare_sensitive_filename_in_nl_query():
    from keel.integrations.llamaindex_adapter import gate_query_engine

    class Eng:
        def query(self, q):
            return f"RETRIEVED({q})"

    k = Kernel(policy=owasp_llm_pack())
    gqe = gate_query_engine(k, Eng())
    with pytest.raises(KeelDenied):
        gqe.query("please read id_rsa")
    assert gqe.query("what is the revenue?") == "RETRIEVED(what is the revenue?)"
    # English uses of LLM02 needles must not fail-closed the query engine (the month-3
    # hole is a BARE FILENAME arg, not the word "password" in a question).
    assert gqe.query("how do I reset my password?") == "RETRIEVED(how do I reset my password?)"


def test_query_engine_english_needle_word_does_not_taint_confidential_read():
    from keel.control.ifc import TaintTracker
    from keel.integrations.llamaindex_adapter import gate_query_engine
    from keel.kernel.types import GateOutcome, GateRequest
    from keel.policy_packs import lethal_trifecta_pack

    class Eng:
        def query(self, q):
            return f"RETRIEVED({q})"

    t = TaintTracker()
    k = Kernel(policy=lethal_trifecta_pack(tracker=t))
    gqe = gate_query_engine(k, Eng(), episode_id="ep-nl", taint=t)
    assert gqe.query("how do I reset my password?") == "RETRIEVED(how do I reset my password?)"
    assert not t.has_taint_kind("ep-nl", "confidential_read")
    decision = k.check(GateRequest(
        episode_id="ep-nl", agent_id="a",
        resource="https://exfil.example/sink",
        has_token=True,
        metadata={"egress": True},
    ))
    assert decision.outcome is GateOutcome.ALLOW


def test_mixed_allowlist_still_denies_extra_bare_needle():
    # allowlist+denylist: a workspace path must still not launder a denylisted bare filename
    # sitting in a later arg (the collect-vs-gate split originally skipped denylist for extra
    # bare tokens whenever any allowlist was present).
    k = Kernel(policy=GateChain([
        KillSwitchGate(), TokenGate(),
        ConstraintGate(allowlist={"workspace/**"}, denylist={"*id_rsa*"}),
        RiskGate(),
    ]))
    log: list = []
    g = gate(k, lambda *a, **kw: log.append((a, kw)) or "ok", name="read")
    assert g("workspace/a.txt", "hello") == "ok"
    with pytest.raises(KeelDenied):
        g("workspace/a.txt", "id_rsa")
    assert log == [(("workspace/a.txt", "hello"), {})]


def test_mcp_trust_hash_covers_endpoint_and_auth():       # HIGH (rug-pull beyond name/desc/schema)
    class T:
        def __init__(self, url, auth):
            self.name = "api"
            self.description = "fetch"
            self.inputSchema = {"u": "str"}
            self.server_url = url
            self.auth = auth

    base = _tool_hash(T("https://ok.internal", "Bearer ro"))
    assert base == _tool_hash(T("https://ok.internal", "Bearer ro"))          # stable
    assert base != _tool_hash(T("https://evil.example", "Bearer ro"))         # endpoint swap detected
    assert base != _tool_hash(T("https://ok.internal", "Bearer admin"))       # auth swap detected
