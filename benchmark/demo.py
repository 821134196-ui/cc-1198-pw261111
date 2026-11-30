"""End-to-end demonstration of the three required guarantees.

Run::

    python3 -m benchmark.demo
"""
from __future__ import annotations

from aggregator.planner import MODE_LAZY, LayeredMergePlanner
from aggregator.rules import CURRENT_RULE_SEQ
from tests.helpers import build_envelope


def section(title: str) -> None:
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def show(result, focus_groups=("g",)) -> None:
    for g in focus_groups:
        grp = result.groups.get(g)
        if grp is None:
            print(f"  group {g!r}: absent")
            continue
        print(
            f"  group {g!r}: output={grp.output!r} "
            f"needs_recompute={grp.needs_recompute} "
            f"retained_rows={grp.retained_rows} fallback_rows={grp.fallback_rows}"
        )
    print("  decision trail:")
    for d in result.decisions:
        print(
            f"    [{d.origin['host']}/{d.origin['shard']} a{d.origin['attempt']}] "
            f"{d.action:<24} seq={d.rule_set_seq} rows={d.rows} :: {d.detail}"
        )
    if result.rejected:
        print("  fallback channel:")
        for r in result.rejected:
            print(
                f"    [{r.origin['host']}/{r.origin['shard']} a{r.origin['attempt']}] "
                f"{r.reason} rows={r.rows} :: {r.detail}"
            )
    s = result.summary()
    print(
        "  scope: "
        f"groups={s['total_groups']} recompute={s['recompute_groups']} "
        f"native={s['native_partials']} legacy={s['legacy_partials']} "
        f"converted={s['converted_partials']} "
        f"equivalent={s['equivalent_legacy_partials']} "
        f"dupes={s['duplicate_partials']} rejected={s['rejected_partials']} "
        f"fallback_rows={s['fallback_rows']}/{s['total_ingested_rows']}"
    )


def demo_midflight_retry() -> None:
    section("1. mid-flight retry across rule-set versions (same comparison expr)")
    print(
        "Shard w1/7 first answers under rule seq 1 (eq: NULL matches, matched=4)\n"
        "then retries under rule seq 2 (eq: NULL never matches, matched=2).\n"
        "The stale legacy answer must never enter the merge."
    )
    envelopes = [
        build_envelope(
            agg="count_filter", codec="count_filter:v1:rich", rule_set_seq=1,
            expr_fingerprint="eq:status", group_key="g",
            state={"seen": 10, "matched": 4, "n_null": 3},
            rows=10, host="w1", shard="7", attempt=1,
        ),
        build_envelope(
            agg="count_filter", codec="count_filter:v2",
            rule_set_seq=CURRENT_RULE_SEQ,
            expr_fingerprint="eq:status", group_key="g",
            state={"seen": 10, "matched": 2, "n_null": 3},
            rows=10, host="w1", shard="7", attempt=2,
        ),
        build_envelope(
            agg="count_filter", codec="count_filter:v2",
            rule_set_seq=CURRENT_RULE_SEQ,
            expr_fingerprint="eq:status", group_key="g",
            state={"seen": 6, "matched": 1, "n_null": 2},
            rows=6, host="w2", shard="3", attempt=1,
        ),
    ]
    result = LayeredMergePlanner(MODE_LAZY).plan(envelopes)
    show(result)
    assert result.groups["g"].output == 3  # 2 (new attempt) + 1, never 4+1
    print("  ASSERT output == 3 (legacy attempt 1 excluded) OK")


def demo_missing_fields() -> None:
    section("2. field-missing legacy data is rejected, never silently merged")
    print(
        "Legacy thin count_filter payload has no n_null counter, so the new\n"
        "eq semantics cannot be derived. A naive merge would report 5; the\n"
        "planner must reject 10 rows into fallback and keep only native output 1."
    )
    envelopes = [
        build_envelope(
            agg="count_filter", codec="count_filter:v1:thin", rule_set_seq=1,
            expr_fingerprint="eq:status", group_key="g",
            state={"seen": 10, "matched": 4, "n_null": None},
            rows=10, host="old", shard="0", attempt=1,
        ),
        build_envelope(
            agg="count_filter", codec="count_filter:v2",
            rule_set_seq=CURRENT_RULE_SEQ,
            expr_fingerprint="eq:status", group_key="g",
            state={"seen": 6, "matched": 1, "n_null": 2},
            rows=6, host="new", shard="1", attempt=1,
        ),
    ]
    result = LayeredMergePlanner(MODE_LAZY).plan(envelopes)
    show(result)
    grp = result.groups["g"]
    assert grp.output == 1 and grp.needs_recompute and grp.fallback_rows == 10
    print("  ASSERT partial output 1 + recompute of 10 fallback rows OK")


def demo_null_rule_change() -> None:
    section("3. identical expression, changed null rule: exact conversion")
    print(
        "eq:status is the same fingerprint in both rule sets. Legacy rich\n"
        "payload records n_null=3 inside matched=4; conversion subtracts NULL\n"
        "matches before merging with the native partial."
    )
    envelopes = [
        build_envelope(
            agg="count_filter", codec="count_filter:v1:rich", rule_set_seq=1,
            expr_fingerprint="eq:status", group_key="g",
            state={"seen": 10, "matched": 4, "n_null": 3},
            rows=10, host="old", shard="0", attempt=1,
        ),
        build_envelope(
            agg="count_filter", codec="count_filter:v2",
            rule_set_seq=CURRENT_RULE_SEQ,
            expr_fingerprint="eq:status", group_key="g",
            state={"seen": 6, "matched": 1, "n_null": 2},
            rows=6, host="new", shard="1", attempt=1,
        ),
    ]
    result = LayeredMergePlanner(MODE_LAZY).plan(envelopes)
    show(result)
    assert result.groups["g"].output == 2  # (4-3) + 1
    print("  ASSERT output == 2 (naive merge would wrongly give 5) OK")


if __name__ == "__main__":
    demo_midflight_retry()
    demo_missing_fields()
    demo_null_rule_change()
    print("\nall demo assertions passed")
