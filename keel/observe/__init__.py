"""keel.observe — read-only observability over the kernel's hash-chained audit log.

The audit chain is the single source of truth for everything that happened in a run.
This package turns that chain into operator-facing views without ever mutating it:

  - AuditReader.load(path)     : load + verify a persisted audit JSONL file
  - run_metrics(records)       : counts per actor/action, tokens, denials, kills, episodes
  - render_timeline(records)   : a compact multi-line terminal timeline
  - render_prometheus(records) : Prometheus text exposition (pass verified=reader.verified)
  - write_prometheus(path, out): load an audit file and write its Prometheus exposition

Pure stdlib; observability is derived from the chain so it can never drift from reality.
"""

from keel.observe.metrics import render_timeline, run_metrics
from keel.observe.prometheus import render_prometheus, write_prometheus
from keel.observe.reader import AuditReader

__all__ = [
    "AuditReader",
    "render_prometheus",
    "render_timeline",
    "run_metrics",
    "write_prometheus",
]
