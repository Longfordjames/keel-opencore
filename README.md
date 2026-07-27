# keel-core

**A security-kernel microkernel for agent orchestration — Apache-2.0 open core.**

Run fleets of (possibly self-improving) agents that are *by construction*
auditable, halt-able, budget-bounded, and provider-pluggable. Every agent action
routes through a trusted kernel: a worker can only touch the world through a
kernel-issued **capability token**; every action is appended to a tamper-evident
SHA-256 **hash chain**; an out-of-band **kill switch** can revoke compute the
agents cannot veto.

```
goal -> Commander -> Scheduler -> [ KERNEL: policy gate . capability token . audit . kill ] -> Worker
                                       ^ no token, no action - every step hash-chained ^
```

## What's in this package

`keel-core` is the dependency-free (pure-stdlib) open core:

- `keel.kernel`     HMAC capability tokens, hash-chained audit, graded kill switch, policy gate chain
- `keel.governance` policy DSL enforcers + unified budget ledger
- `keel.runtime`    orchestrator / commander wiring
- `keel.scheduler`  budget-bounded scheduling
- `keel.workers`    local stub / local-command / claude-subagent workers (stdlib only)
- `keel.sandbox`    scoped-dir + isolated worker
- `keel.integrations` drop-in gates for LangGraph / OpenAI Agents / CrewAI / AutoGen
- `keel.observe`    audit reader, replay, metrics, prometheus export, dashboard
- `keel.improve`    bounded, kernel-gated self-improvement loop
- `keel.eval`       promotion gate + verdicts
- `keel.cli`        the `keel` command-line entry point

## What's NOT here (the closed seam)

`keel.pro` — multi-provider cloud workers (Gemini/Bedrock/raw API), LLM planners,
and Cursor Composer integration — is **not** part of this Apache-2.0 distribution.
The open core never imports it; `keel.pro` is intentionally absent from this
package and the build excludes it. The core suite passes with `keel.pro` gone,
which is the whole point: the security kernel stands alone and is independently
auditable.

## Install

```bash
pip install keel-core
keel --help
```

## License

Apache-2.0. See `LICENSE`.
