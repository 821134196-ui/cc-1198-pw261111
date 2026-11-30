"""CPU-overhead and fallback-scope benchmark.

Measures, with :func:`time.process_time` (process CPU, not wall clock):

* ingress-adapter CPU per envelope (framing decode + header validation +
  versioned payload decode + rule lookup + dedupe), split by execution mode;
* merge-layer CPU, including where the null-rule conversion actually runs
  (ingress in eager mode, merge in lazy mode);
* conversion overhead isolated against a native-only baseline;
* fallback scope: rejected partials, recompute groups and recompute row
  fraction when a configurable share of legacy producers emits thin
  (field-missing) payloads.

Run::

    python3 -m benchmark.bench
"""
from __future__ import annotations

import argparse
import gc
import statistics
import time
from dataclasses import dataclass

from aggregator.encoding import decode_envelope, encode_envelope
from aggregator.planner import MODE_EAGER, MODE_LAZY, LayeredMergePlanner
from aggregator.rules import CURRENT_RULE_SEQ
from aggregator.state import decode_state, encode_state


@dataclass
class Scenario:
    n_groups: int
    partials_per_group: int
    legacy_share: float
    thin_share: float  # fraction of legacy partials missing new-rule fields
    retries: int  # extra mid-flight retry envelopes per producer identity


def _cf_envelope(*, seq, codec, state, group, host, shard, attempt, rows):
    header = {
        "rule_set_seq": seq,
        "agg": "count_filter",
        "expr_fingerprint": "eq:status",
        "group_key": group,
        "codec": codec,
        "rows": rows,
        "producer": {"host": host, "shard": shard, "attempt": attempt},
    }
    return encode_envelope(header, encode_state(codec, state))


def _mm_envelope(*, seq, codec, state, group, host, shard, attempt, rows):
    header = {
        "rule_set_seq": seq,
        "agg": "minmax",
        "expr_fingerprint": "minmax:price",
        "group_key": group,
        "codec": codec,
        "rows": rows,
        "producer": {"host": host, "shard": shard, "attempt": attempt},
    }
    return encode_envelope(header, encode_state(codec, state))


def _sum_envelope(*, seq, codec, state, group, host, shard, attempt, rows):
    header = {
        "rule_set_seq": seq,
        "agg": "sum",
        "expr_fingerprint": "sum:amount",
        "group_key": group,
        "codec": codec,
        "rows": rows,
        "producer": {"host": host, "shard": shard, "attempt": attempt},
    }
    return encode_envelope(header, encode_state(codec, state))


def build_envelopes(scn: Scenario, agg: str, force_native: bool = False) -> list[bytes]:
    """Deterministic mixed-version workload.

    Within each group the first ``legacy_share`` of partials is produced by
    legacy executors; ``thin_share`` of those omit the fields the new null
    rule needs. Retries re-emit every K-th identity at a higher attempt and
    (for legacy identities) under the new rule set, modeling a rollout that
    reaches executors mid-flight.

    When ``force_native`` is set the same identities, row counts and retry
    pattern are emitted but every envelope uses the current rule set and
    native codec, giving an equal-size baseline with zero conversion work.
    """
    envelopes: list[bytes] = []
    n_legacy = round(scn.partials_per_group * scn.legacy_share)
    n_thin = round(n_legacy * scn.thin_share)

    for g in range(scn.n_groups):
        group = f"grp-{g:05d}"
        for p in range(scn.partials_per_group):
            host = f"host-{p % 16}"
            shard = f"{g}-{p}"
            rows = 1000
            is_legacy = (not force_native) and p < n_legacy
            is_thin = is_legacy and p < n_thin
            if agg == "count_filter":
                if is_legacy and is_thin:
                    env = _cf_envelope(
                        seq=1, codec="count_filter:v1:thin",
                        state={"seen": rows, "matched": 40, "n_null": None},
                        group=group, host=host, shard=shard, attempt=1, rows=rows,
                    )
                elif is_legacy:
                    env = _cf_envelope(
                        seq=1, codec="count_filter:v1:rich",
                        state={"seen": rows, "matched": 40, "n_null": 12},
                        group=group, host=host, shard=shard, attempt=1, rows=rows,
                    )
                else:
                    env = _cf_envelope(
                        seq=2, codec="count_filter:v2",
                        state={"seen": rows, "matched": 28, "n_null": 12},
                        group=group, host=host, shard=shard, attempt=1, rows=rows,
                    )
            elif agg == "minmax":
                if is_legacy and is_thin:
                    env = _mm_envelope(
                        seq=1, codec="minmax:v1:thin",
                        state={"min": float("-inf"), "max": 9.0},
                        group=group, host=host, shard=shard, attempt=1, rows=rows,
                    )
                elif is_legacy:
                    env = _mm_envelope(
                        seq=1, codec="minmax:v1:rich",
                        state={
                            "min": float("-inf"), "max": float("inf"),
                            "nn_min": 1.0, "nn_max": 9.0, "n_nonnull": 800,
                        },
                        group=group, host=host, shard=shard, attempt=1, rows=rows,
                    )
                else:
                    env = _mm_envelope(
                        seq=2, codec="minmax:v2",
                        state={"min": 2.0, "max": 8.0, "n_nonnull": 900},
                        group=group, host=host, shard=shard, attempt=1, rows=rows,
                    )
            else:  # sum
                env = _sum_envelope(
                    seq=1 if is_legacy else 2,
                    codec="sum:v1" if is_legacy else "sum:v2",
                    state={"total": 12.5 * rows},
                    group=group, host=host, shard=shard, attempt=1, rows=rows,
                )
            envelopes.append(env)

            # mid-flight retry: every `retries`-th identity gets a newer
            # attempt, emitted under the current rule set when rolling out
            if scn.retries and p % max(1, scn.partials_per_group // scn.retries) == 0:
                if agg == "count_filter":
                    retry = _cf_envelope(
                        seq=CURRENT_RULE_SEQ, codec="count_filter:v2",
                        state={"seen": rows, "matched": 28, "n_null": 12},
                        group=group, host=host, shard=shard, attempt=2, rows=rows,
                    )
                elif agg == "minmax":
                    retry = _mm_envelope(
                        seq=CURRENT_RULE_SEQ, codec="minmax:v2",
                        state={"min": 2.0, "max": 8.0, "n_nonnull": 900},
                        group=group, host=host, shard=shard, attempt=2, rows=rows,
                    )
                else:
                    retry = _sum_envelope(
                        seq=CURRENT_RULE_SEQ, codec="sum:v2",
                        state={"total": 12.5 * rows},
                        group=group, host=host, shard=shard, attempt=2, rows=rows,
                    )
                envelopes.append(retry)
    return envelopes


def _bench(fn, repeats: int) -> list[float]:
    timings = []
    for _ in range(repeats):
        gc.collect()
        t0 = time.process_time()
        fn()
        timings.append(time.process_time() - t0)
    return timings


def bench_conversion_micro(n: int) -> dict:
    """Tight-loop cost of the rule conversions themselves."""
    from aggregator.rules import conversion_spec, convert_state

    cf_spec = conversion_spec("count_filter", "eq:status", 1, CURRENT_RULE_SEQ)
    mm_spec = conversion_spec("minmax", "minmax:price", 1, CURRENT_RULE_SEQ)
    sum_spec = conversion_spec("sum", "sum:amount", 1, CURRENT_RULE_SEQ)
    cf_state = {"seen": 1000, "matched": 40, "n_null": 12}
    mm_state = {
        "min": float("-inf"), "max": float("inf"),
        "nn_min": 1.0, "nn_max": 9.0, "n_nonnull": 800,
    }
    sum_state = {"total": 12500.0}

    def cf_convert():
        for _ in range(n):
            convert_state(cf_spec, cf_state)

    def mm_convert():
        for _ in range(n):
            convert_state(mm_spec, mm_state)

    def sum_equiv():
        for _ in range(n):
            convert_state(sum_spec, sum_state)

    return {
        "iterations": n,
        "count_filter_convert_us": (
            statistics.median(_bench(cf_convert, 5)) / n * 1e6
        ),
        "minmax_convert_us": statistics.median(_bench(mm_convert, 5)) / n * 1e6,
        "sum_equivalent_pass_us": (
            statistics.median(_bench(sum_equiv, 5)) / n * 1e6
        ),
    }


def bench_ingress_primitives(n: int) -> dict:
    """Micro-cost of the adapter primitives themselves."""
    env = _cf_envelope(
        seq=1, codec="count_filter:v1:rich",
        state={"seen": 1000, "matched": 40, "n_null": 12},
        group="g", host="h", shard="s", attempt=1, rows=1000,
    )

    def framing_only():
        for _ in range(n):
            decode_envelope(env)

    def full_adapter():
        for _ in range(n):
            header, payload = decode_envelope(env)
            decode_state(header["codec"], payload)

    framing = statistics.median(_bench(framing_only, 5))
    full = statistics.median(_bench(full_adapter, 5))
    return {
        "iterations": n,
        "framing_decode_us_per_env": framing / n * 1e6,
        "framing_plus_payload_us_per_env": full / n * 1e6,
        "payload_decode_us_per_env": (full - framing) / n * 1e6,
    }


def run(scn: Scenario, repeats: int = 5) -> dict:
    report: dict = {"scenario": scn.__dict__}
    for agg in ("count_filter", "minmax", "sum"):
        envelopes = build_envelopes(scn, agg)
        n_env = len(envelopes)
        agg_report: dict = {"envelopes": n_env}

        for mode in (MODE_EAGER, MODE_LAZY):
            def run_once():
                return LayeredMergePlanner(mode).plan(envelopes, measure=True)

            # warm-up
            warm = run_once()
            ingress, merge_cpu, totals = [], [], []
            summaries = []
            for _ in range(repeats):
                gc.collect()
                res = run_once()
                ingress.append(res.ingress_cpu_s)
                merge_cpu.append(res.merge_cpu_s)
                totals.append(res.total_cpu_s)
                summaries.append(res.summary())

            s = summaries[0]
            agg_report[mode] = {
                "ingress_cpu_s": statistics.median(ingress),
                "merge_cpu_s": statistics.median(merge_cpu),
                "total_cpu_s": statistics.median(totals),
                "us_per_envelope": statistics.median(totals) / n_env * 1e6,
                "ingress_share_pct": (
                    statistics.median(ingress)
                    / statistics.median(totals)
                    * 100.0
                ),
                "native_partials": s["native_partials"],
                "legacy_partials": s["legacy_partials"],
                "converted_partials": s["converted_partials"],
                "equivalent_legacy_partials": s["equivalent_legacy_partials"],
                "duplicate_partials": s["duplicate_partials"],
                "rejected_partials": s["rejected_partials"],
                "recompute_groups": s["recompute_groups"],
                "fallback_rows": s["fallback_rows"],
                "fallback_row_pct": (
                    s["fallback_rows"] / max(1, s["total_ingested_rows"]) * 100.0
                ),
            }
            # correctness invariant: both modes must agree per group
            if mode == MODE_LAZY:
                lazy_groups = {k: v.output for k, v in warm.groups.items()}
            else:
                eager_groups = {k: v.output for k, v in warm.groups.items()}
        assert eager_groups == lazy_groups, "eager/lazy divergence"

        # equal-size native baseline: same identities, rows and retry count,
        # zero conversion work -- isolates the mixed-version overhead
        native_env = build_envelopes(scn, agg, force_native=True)
        assert len(native_env) == n_env
        native_t = statistics.median(
            _bench(
                lambda: LayeredMergePlanner(MODE_LAZY).plan(native_env), repeats
            )
        )
        mixed_t = agg_report[MODE_LAZY]["total_cpu_s"]
        agg_report["native_baseline_cpu_s"] = native_t
        agg_report["mixed_version_overhead_pct"] = (
            (mixed_t - native_t) / native_t * 100.0
        )
        report[agg] = agg_report
    return report


def _fmt_table(report: dict) -> str:
    lines = []
    scn = report["scenario"]
    lines.append(
        f"scenario: {scn['n_groups']} groups x {scn['partials_per_group']} "
        f"partials, legacy_share={scn['legacy_share']:.0%}, "
        f"thin_share={scn['thin_share']:.0%}, retries={scn['retries']}"
    )
    header = (
        f"{'agg':<13}{'mode':<7}{'total ms':>10}{'ingress ms':>12}"
        f"{'merge ms':>10}{'us/env':>9}{'ingr %':>8}{'conv':>6}"
        f"{'reject':>7}{'fb rows %':>10}"
    )
    lines.append(header)
    lines.append("-" * len(header))
    for agg in ("count_filter", "minmax", "sum"):
        r = report[agg]
        for mode in (MODE_EAGER, MODE_LAZY):
            m = r[mode]
            lines.append(
                f"{agg:<13}{mode:<7}"
                f"{m['total_cpu_s'] * 1e3:>10.2f}"
                f"{m['ingress_cpu_s'] * 1e3:>12.2f}"
                f"{m['merge_cpu_s'] * 1e3:>10.2f}"
                f"{m['us_per_envelope']:>9.1f}"
                f"{m['ingress_share_pct']:>7.1f}%"
                f"{m['converted_partials']:>6}"
                f"{m['rejected_partials']:>7}"
                f"{m['fallback_row_pct']:>9.1f}%"
            )
        lines.append(
            f"{agg:<13}{'base':<7}{r['native_baseline_cpu_s'] * 1e3:>10.2f}"
            f"    mixed-version overhead vs native baseline: "
            f"{r['mixed_version_overhead_pct']:+.1f}%"
        )
    lines.append(
        "\nnote: 'conv' counts applied conversions. Eager converts legacy "
        "partials at ingress\nbefore a newer retry attempt can supersede "
        "them; lazy converts only the surviving winners,\nso its count can "
        "be lower. Per-group outputs are identical in both modes."
    )
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", type=int, default=200)
    ap.add_argument("--partials", type=int, default=40)
    ap.add_argument("--repeats", type=int, default=5)
    args = ap.parse_args()

    micro = bench_ingress_primitives(20_000)
    print("== ingress adapter micro-cost ==")
    for k, v in micro.items():
        print(f"  {k}: {v:.3f}" if isinstance(v, float) else f"  {k}: {v}")

    conv = bench_conversion_micro(50_000)
    print("\n== null-rule conversion micro-cost (per partial) ==")
    for k, v in conv.items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")

    for thin in (0.0, 0.25, 0.5):
        scn = Scenario(
            n_groups=args.groups,
            partials_per_group=args.partials,
            legacy_share=0.5,
            thin_share=thin,
            retries=4,
        )
        report = run(scn, repeats=args.repeats)
        print()
        print(_fmt_table(report))


if __name__ == "__main__":
    main()
