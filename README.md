# Keel

**Bounded self-improvement built for a long horizon — typically on the order of
~15 days — without losing the plot, the budget, or the kill switch.**

Most agent demos last minutes. Real work does not.

**Keel** (`keel-core` **0.1.0**) is an Apache-2.0 **security-kernel microkernel**
for agent orchestration. Every privileged action must pass a tiny trusted referee:
capability token, policy gate, hash-chained audit, out-of-band kill. On top of that
sits `ImproveLoop` — **bounded recursive self-improvement** with hard brakes
(iteration cap, kill, budget, drift, promotion / quarantine).

That control plane is what makes a **~15-day** improve arc thinkable: not a polite
prompt, but mediation that never looks away. (This repository ships the gates and
demos that prove them; calendar length is how you *run* the loop — via
`max_iters`, budget, and operator kill — not a hardcoded timer in the package.)

```
day 1 ─────────────────────────────── day ~15
  plan → act → check → improve → …
           ▲
     KERNEL every step
     (permission · sealed log · emergency stop · budget · promotion)
```

Open core. Pure Python. **`dependencies = []`** — zero runtime third-party deps
so the trusted core stays auditable. Python **≥ 3.10**. No API keys for the demos
below.

---

## The core idea in one breath

A two-week self-improve loop is useless if it can rewrite itself into a mess, burn
the budget, hide its tracks, or ignore “please stop.”

Keel’s answer (all mediated in `keel.kernel`):

| Guarantee | What it means |
|---|---|
| **No token → no action** | HMAC capability tokens + quota / TTL / scope (`keel.kernel.tokens`) |
| **Sealed black box** | Append-only SHA-256 hash chain; `kernel.verify()` checks consistency |
| **Kill you can’t veto** | Out-of-band `KillSwitch`; agents neither trigger nor override it |
| **Bounded improve** | `ImproveLoop`: `max_iters`, budget ledger, drift halt, promotion gate |
| **Fail-closed promotion** | No safety evidence → escalate; integrity / kill → `QUARANTINE` (keep evidence) |

Analogies: phone OS permissions · bank vault with a daily limit · airplane black box.

---

## Try the control plane in one minute

Open-core demos compress the machinery into seconds. Same gates you’d rely on across
a multi-day arc.

```bash
git clone https://github.com/Longfordjames/keel-opencore.git
cd keel-opencore
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e .
keel run --goal "build a tiny helper" --worker stub --audit /tmp/keel-run.jsonl
```

Look for a short **`[OK]`** line: work ran through the kernel, audit verified.

If `keel` isn’t on your PATH:

```bash
python -m keel.cli run --goal "build a tiny helper" --worker stub --audit /tmp/keel-run.jsonl
```

Then:

```bash
keel verify --audit /tmp/keel-run.jsonl
keel observe --audit /tmp/keel-run.jsonl
keel doctor
```

---

## Long-horizon self-improvement — the centerpiece

`keel.improve.ImproveLoop` runs the same goal again and again **through the
kernel**, scores each attempt with *your* verifier (`list[bool]`), and only accepts
what the **promotion gate** allows.

**Shipped defaults** (source): `max_iters=5`, `drift_halt=0.15`, `target_score=1.0`,
optional `BudgetLedger` + `cost_per_iter`. CLI: `keel improve --goal … --max-iters N`
(default N=5).

| Brake | Halt / effect (from `ImproveLoop`) |
|---|---|
| Kill active (`FREEZE` / quota-zero) | `halted=kill_active` |
| Budget can’t afford next iter | `halted=budget_exhausted` |
| Score regresses past `drift_halt` | `halted=drift_regression` |
| Promotion `QUARANTINE` | hard stop; keep evidence |
| `best_score >= target_score` | accept and stop |
| `max_iters` reached | stop even if target unmet |
| Gate `ESCALATE` (abstain) | surfaces `escalated=True`; does **not** accept that candidate; loop may continue |

**Product horizon:** these brakes are how a **~15-day** bounded self-recursive
loop stays survivable. Open-core examples use **`StubWorker`** (deterministic, no
LLM, no network) so anyone can reproduce the control plane in seconds. Wire real
workers when ready; the same gates stay underneath.

```bash
keel improve --goal "harden the slugify utility" --max-iters 3 --audit /tmp/keel-improve.jsonl
python examples/self_improve_real.py
```

---

## Watch a rogue agent get stopped

```bash
python examples/adversarial_demo.py
```

Six attacks contained by construction: frozen authorize denied · quota cap ·
policy denylist · mid-run revoke · audit tamper detected · runaway worker
**SIGKILL** via `ProcessRegistryEnforcer` (default signal `SIGKILL`).

When an agent *lies* about the resource it touches:

```bash
python examples/layer3_sandbox.py
```

Linux **user-namespace** jail (`keel.sandbox.namespace`): secrets / egress absent;
in-scope work still runs. May skip if unprivileged namespaces aren’t available —
kernel demos still work. Stronger OS path: **Landlock** (`keel.sandbox.landlock`).
`ScopedSandbox` is **advisory** path hygiene (Python-land), not a hostile-process
proof by itself.

---

## What’s in this package (source map)

| Package / module | Role |
|---|---|
| `keel.kernel` | Tokens, policy gates, audit chain, kill, Merkle / transparency, caveats, signing hooks |
| `keel.runtime` / `keel.scheduler` | `Orchestrator`, `Commander`, DAG / budget-aware scheduling |
| `keel.improve` / `keel.eval` | `ImproveLoop`, `PromotionGate`, verdicts |
| `keel.governance` | `BudgetLedger`; process / file / command / cloud-IAM *enforcer interfaces* |
| `keel.sandbox` | Scoped dir, isolated worker, namespaces, Landlock |
| `keel.observe` | Audit reader, timeline, metrics, Prometheus, replay, dashboard |
| `keel.integrations` | Gates under LangGraph, CrewAI, OpenAI Agents, AutoGen, LlamaIndex, Temporal, MCP |
| `keel.workers` | Stub, local-command, Claude-subagent, routing (stdlib) |
| `keel.cli` / `keel.serve` | `keel` CLI + HTTP control plane |
| `keel.policy_dsl` | Optional YAML policy (`pip install 'keel-core[policy]'` → PyYAML) |

**Not shipped here:** `keel.pro` is excluded from the build
(`pyproject.toml` exclude; `import keel.pro` fails). The open core never imports it.
Source comments describe the closed seam as multi-provider workers, LLM planners,
and real kill backends (cloud IAM / firewall / power) — see “Keel Pro” below.

---

## Drop it under the stack you already use

Keel is not another agent framework. Adapters wrap tool / node / activity calls so
each privileged invocation hits authorize → **actual resources from args** (not
just the tool name) → audit → kill. Frameworks are **not** runtime dependencies;
adapters lazy-load / duck-type.

```bash
python examples/keel_under_crewai.py
python examples/keel_under_openai_agents.py
# requires LangGraph installed:
# python examples/keel_under_langgraph.py
```

---

## Examples

| Script | What it shows |
|---|---|
| `examples/self_improve_real.py` | Bounded `ImproveLoop` + verifier |
| `examples/full_tour.py` | Run → observe → verify → checkpoint → improve → kill → bench |
| `examples/adversarial_demo.py` | Six attacks contained |
| `examples/layer3_sandbox.py` | Namespace jail vs lying agent |
| `examples/showcase_build_library.py` | Multi-task DAG + mid-run kill |
| `examples/keel_under_*.py` | Kernel under existing frameworks |
| `examples/transparency_proof.py` | Merkle / transparency surface |
| `examples/multi_provider.py` / `real_multiagent_run.py` | Multi-worker / multi-agent wiring |

```bash
python examples/full_tour.py
python examples/showcase_build_library.py
```

---

## CLI

| Command | What it does |
|---|---|
| `keel run` | Orchestrate one goal (`--worker stub\|claude`, `--audit`, `--audit-mode`) |
| `keel improve` | Bounded ImproveLoop (`--max-iters`, `--audit`) |
| `keel verify` | Keyless or attested audit verify (`--checkpoint` / `--anchor` + key) |
| `keel observe` | Metrics + timeline (`--prometheus` optional) |
| `keel checkpoint` | Detached HMAC over chain tail |
| `keel anchor` | Signed Merkle anchor (truncation / rollback detection) |
| `keel prove` | RFC 6962–style inclusion proof for one record |
| `keel bench` | Deterministic unsafe-op interception benchmark |
| `keel serve` | Local HTTP control plane (default port **8770**) |
| `keel doctor` | Environment map (default exit 0; `--strict` for CI) |
| `keel version` | Print version |

```bash
keel --help
pip install -e '.[dev]'      # pytest + YAML policy for development
pip install -e '.[policy]'   # PyYAML only
```

---

## Honest limits (read this)

- **Keyless `verify()`** is tamper-**evident** for non-re-chained edits. A full
  re-hash, tail truncation, or empty chain can still “verify” vacuously — use
  `checkpoint` / `anchor` with a key kept **outside** the agent process for the
  attested path. `PromotionGate` today reads keyless `audit_verified` unless you
  wire attestation yourself.
- **Kill levels:** FREEZE / quota-zero are real control-plane flags. Tracked PIDs
  can be **SIGKILL**’d via `ProcessRegistryEnforcer`. Higher levels
  (`IAM_REVOKE` / `NETWORK_CUT` / `POWER_OFF`) are **simulated in-process** in
  this open core; real cloud / firewall / power backends are the Pro seam.
- **Sandbox:** `ScopedSandbox` = advisory; namespaces + Landlock = OS paths,
  Linux / feature dependent.
- **Default `--audit-mode error`:** refuses silently reusing a non-empty audit file
  (won’t fork the chain by accident).
- **Claude worker** is optional; core demos use `--worker stub`. `keel doctor`
  may report MISSING claude — that is OK.

---

## Why a ~15-day loop needs a kernel

1. **Permission is structural** — without a token, privileged action cannot proceed  
2. **Memory is sealed** — quiet edits break the hash chain  
3. **Stop means stop** — out-of-band kill; agents don’t get a vote  
4. **The horizon has a ceiling** — `max_iters`, budget, drift, promotion  
5. **The trusted core is tiny** — stdlib-only open core (`dependencies = []`)  
6. **It meets you where you are** — under LangGraph / CrewAI / OpenAI Agents / …

Minutes prove the demo. **Days** are what the control plane is for.
Keel is built for the days.

---

## And then there is Keel Pro

> **Not in this repository.** `keel.pro` is excluded from the Apache-2.0 open-core
> build and cannot be imported here. What follows is the closed seam under active
> **development and testing** — source comments already name parts of it
> (multi-provider workers, LLM planners, real kill backends); the larger shape
> is where the horizon goes next.

What you have open here is the **open core** — the auditable security kernel,
small enough to read, strict enough to trust, ready to bound a **~15-day**
improve arc.

Something else is already moving behind the curtain.

**Keel Pro** is built as a kernel at **Linux-kernel scale** — not a library
wrapper, not a prompt layer — for **local AI computers**: machines that don’t
just chat, but *act* on-device.

Where this repo shows **days**, Pro is aimed at **months — and up to a year** —
of **agent-swarm self-recursive iteration** with a memory sub-system for up to 3 years: an **autoloop** shaped as an
**antifragile** dynamical system. Bounds, feedback, quarantine, and promotion
wired so the swarm keeps pressing under stress instead of quietly rotting.

The target is not another chat demo. It is **targetting scientific problems** —
search spaces where a single agent, a single night, or a single machine is not
enough. The loop treats accelerators as first-class fuel: **GPU**, **QPU**, and
the rest of the heterogeneous fabric, under the same permission / audit / kill
discipline — so a year-long swarm does not become an unaccountable burn.

From the open-core seam notes already in-tree, Pro is also where **multi-provider
cloud workers**, **LLM planners**, and **real** enforcement backends (cloud IAM,
firewall, power — beyond the in-process simulations here) live.

The open core teaches the rules of the road.
Pro is the engine for the expedition.

No release date. No full feature list. **Not in this repository.**
When it lands, you will know — because the problems worth a year of swarm time
will need a kernel denser than a wish, and a loop that gets sharper under fire.

Watch this space.

---

## License

Apache-2.0. See [`LICENSE`](LICENSE).
