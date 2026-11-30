# Version-tolerant aggregation intermediate-state merge

Aggregator executors are deployed mixed: during a rollout both legacy and
current executors emit intermediate state for the **same comparison
expressions**, while the **null-handling rules** attached to those
expressions have changed. This package implements:

1. a **versioned envelope encoding** for intermediate state;
2. a **rule registry** that converts legacy state to current null semantics
   where the payload carries enough information, and marks it unrecoverable
   otherwise;
3. a **layered merge planner** that separates partials by rule set, converts
   at the ingress (eager) or at merge time (lazy), dedupes mid-flight
   retries, and sends unusable partials to a scoped fallback/recompute
   channel instead of guessing.

## Modeled rule change

| aggregation | expression fingerprint | rule set 1 (legacy) | rule set 2 (current) |
|---|---|---|---|
| `count_filter` | `eq:<col>` | NULL rows **match** | NULL **never matches**, counted in `n_null` |
| `count_filter` | `ne/gt/lt/ge/le:<col>` | NULL never matches | unchanged |
| `minmax` | `minmax:<col>` | NULL treated as ±infinity extreme | NULL skipped; extrema cover non-null rows |
| `sum` | `sum:<col>` | NULL contributes zero | unchanged |

The expression fingerprint is identical across rule sets — only the null
rule changes — so conversions are keyed by
`(aggregation, operator, from_seq, to_seq)`, not by the fingerprint string.

### Conversion outcomes

- **equivalent** — semantics unchanged; state reused as-is (no per-partial
  conversion work).
- **convertible** — semantics changed but the legacy payload has the fields
  needed to recompute exactly:
  - `count_filter/eq`: `matched_new = matched - n_null`;
  - `minmax`: primary extrema are replaced by the recorded non-null-only view.
- **incompatible / missing fields** — thin legacy payloads (`n_null` or
  non-null extrema absent) cannot be converted. They are **rejected by
  rule** and routed to fallback; the planner never invents a value for a
  missing field.

## Layout

```
aggregator/
  encoding.py   versioned binary envelope (magic + schema + JSON header + payload)
  state.py      per-version state codecs, canonical states, commutative merges
  rules.py      rule-set registry, conversion specs, null-rule transforms
  planner.py    ingress adapter, rule separation, merge + fallback planner
tests/          38 unittest cases (encoding, rules, retries, fallback, modes)
benchmark/
  bench.py      CPU micro/macro benchmark and fallback-scope measurement
  demo.py       end-to-end demonstration of the three correctness guarantees
```

## Key planner guarantees

- **Mid-flight retry safety.** Producer identity is `(host, shard)` with an
  `attempt` number. The highest attempt wins; equal attempts are accepted
  only as byte-identical duplicates (otherwise `conflicting_attempt`), and
  stale attempts are dropped without ever touching a merge accumulator. A
  retry produced under the new rule set therefore fully supersedes a legacy
  attempt for the same shard.
- **No silent merge of under-specified state.** Missing-field partials are
  rejected both at the ingress gate (eager) and again defensively at the
  merge gate (lazy). Native evidence for the group is still merged, so the
  output is marked partial and fallback is scoped to the rejected row
  ranges rather than the whole group.
- **Mode equivalence.** Eager and lazy modes produce identical per-group
  outputs; they differ only in which layer spends the conversion CPU and
  records the audit decision.
- **Full audit trail.** Every envelope yields a `Decision`; every rejection
  yields a `RejectedItem` with reason, provenance and row count.

## Run

```bash
python3 -m unittest discover -s tests -v
python3 -m benchmark.demo
python3 -m benchmark.bench --groups 200 --partials 40 --repeats 5
```

## Measured costs (reference machine, Python 3.11, process CPU)

Micro-benchmarks per envelope / per partial:

- envelope framing decode: ~3.3 µs; versioned payload decode adds ~0.2–0.4 µs;
- null-rule conversion: ~0.34 µs (`count_filter`), ~0.43 µs (`minmax`),
  ~0.19 µs for an equivalent (no-op) pass.

Macro workload (200 groups × 40 partials, 50 % legacy, 4 retries per group):

- ingress adaptation takes ~80–90 % of total planner CPU; merge takes the
  rest;
- mixed-version overhead versus an equal-size all-native baseline is
  roughly +2–7 %;
- eager vs lazy total CPU is within run-to-run noise (~10–12 µs per
  envelope either way); eager shifts conversion work into the ingress
  phase, lazy shifts it into the merge phase;
- fallback scope scales exactly with the thin-payload share: 25 % thin
  legacy partials → 11.4 % of ingested rows recomputed; 50 % → 22.7 %,
  affecting only the groups that actually contain rejected evidence.
