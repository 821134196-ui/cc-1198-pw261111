import math
import unittest

from aggregator.planner import (
    MODE_EAGER,
    MODE_LAZY,
    LayeredMergePlanner,
)
from tests.helpers import build_envelope


def cf_v2(matched, n_null, seen, *, group, host, shard, attempt=1, rows=None):
    return build_envelope(
        agg="count_filter",
        codec="count_filter:v2",
        rule_set_seq=2,
        expr_fingerprint="eq:status",
        group_key=group,
        state={"seen": seen, "matched": matched, "n_null": n_null},
        rows=seen if rows is None else rows,
        host=host,
        shard=shard,
        attempt=attempt,
    )


def cf_v1_rich(matched, n_null, seen, *, group, host, shard, attempt=1, rows=None):
    return build_envelope(
        agg="count_filter",
        codec="count_filter:v1:rich",
        rule_set_seq=1,
        expr_fingerprint="eq:status",
        group_key=group,
        state={"seen": seen, "matched": matched, "n_null": n_null},
        rows=seen if rows is None else rows,
        host=host,
        shard=shard,
        attempt=attempt,
    )


def cf_v1_thin(matched, seen, *, group, host, shard, attempt=1):
    return build_envelope(
        agg="count_filter",
        codec="count_filter:v1:thin",
        rule_set_seq=1,
        expr_fingerprint="eq:status",
        group_key=group,
        state={"seen": seen, "matched": matched, "n_null": None},
        rows=seen,
        host=host,
        shard=shard,
        attempt=attempt,
    )


def mm_v2(lo, hi, n, *, group, host, shard, attempt=1, rows=None):
    return build_envelope(
        agg="minmax",
        codec="minmax:v2",
        rule_set_seq=2,
        expr_fingerprint="minmax:price",
        group_key=group,
        state={"min": lo, "max": hi, "n_nonnull": n},
        rows=n if rows is None else rows,
        host=host,
        shard=shard,
        attempt=attempt,
    )


def mm_v1_rich(lo, hi, nn_lo, nn_hi, n, *, group, host, shard, attempt=1):
    return build_envelope(
        agg="minmax",
        codec="minmax:v1:rich",
        rule_set_seq=1,
        expr_fingerprint="minmax:price",
        group_key=group,
        state={
            "min": lo,
            "max": hi,
            "nn_min": nn_lo,
            "nn_max": nn_hi,
            "n_nonnull": n,
        },
        rows=n,
        host=host,
        shard=shard,
        attempt=attempt,
    )


def mm_v1_thin(lo, hi, *, group, host, shard, attempt=1):
    return build_envelope(
        agg="minmax",
        codec="minmax:v1:thin",
        rule_set_seq=1,
        expr_fingerprint="minmax:price",
        group_key=group,
        state={"min": lo, "max": hi},
        rows=8,
        host=host,
        shard=shard,
        attempt=attempt,
    )


def sum_v1(total, *, group, host, shard, attempt=1):
    return build_envelope(
        agg="sum",
        codec="sum:v1",
        rule_set_seq=1,
        expr_fingerprint="sum:amount",
        group_key=group,
        state={"total": total},
        rows=4,
        host=host,
        shard=shard,
        attempt=attempt,
    )


class MixedVersionMergeTests(unittest.TestCase):
    def test_eq_null_rule_change_converts_legacy_before_merge(self):
        # legacy executor: 4 "matches" include 3 NULL rows -> true matches = 1
        # current executor: matched=1, n_null=2
        envelopes = [
            cf_v1_rich(matched=4, n_null=3, seen=10, group="g", host="old", shard="0"),
            cf_v2(matched=1, n_null=2, seen=6, group="g", host="new", shard="1"),
        ]
        for mode in (MODE_EAGER, MODE_LAZY):
            with self.subTest(mode=mode):
                result = LayeredMergePlanner(mode).plan(envelopes)
                grp = result.groups["g"]
                self.assertFalse(grp.needs_recompute)
                self.assertEqual(grp.output, 2)  # 1 + 1, never 5
                self.assertEqual(grp.merged_state["n_null"], 5)
                self.assertEqual(result.rejected_partials, 0)
                self.assertEqual(result.converted_partials, 1)

    def test_equivalent_legacy_merges_without_conversion_count(self):
        # sum's null rule never changed: legacy partials pass straight through
        envelopes = [
            sum_v1(10.0, group="g", host="old", shard="0"),
            sum_v1(5.0, group="g", host="old", shard="1"),
        ]
        result = LayeredMergePlanner(MODE_LAZY).plan(envelopes)
        self.assertEqual(result.groups["g"].output, 15.0)
        self.assertEqual(result.equivalent_legacy_partials, 2)
        self.assertEqual(result.converted_partials, 0)

    def test_minmax_null_as_extremum_rewritten_from_rich_payload(self):
        envelopes = [
            mm_v1_rich(
                -math.inf, math.inf, -5.0, 9.0, 7,
                group="g", host="old", shard="0",
            ),
            mm_v2(2.0, 4.0, 3, group="g", host="new", shard="1"),
        ]
        result = LayeredMergePlanner(MODE_LAZY).plan(envelopes)
        grp = result.groups["g"]
        self.assertFalse(grp.needs_recompute)
        self.assertEqual(grp.output, {"min": -5.0, "max": 9.0})

    def test_eager_and_lazy_produce_identical_results(self):
        envelopes = [
            cf_v1_rich(4, 3, 10, group="g1", host="h", shard="0"),
            cf_v2(1, 2, 6, group="g1", host="h", shard="1"),
            mm_v1_rich(
                -math.inf, math.inf, -5.0, 9.0, 7,
                group="g2", host="h", shard="2",
            ),
            sum_v1(3.0, group="g3", host="h", shard="3"),
        ]
        eager = LayeredMergePlanner(MODE_EAGER).plan(envelopes)
        lazy = LayeredMergePlanner(MODE_LAZY).plan(envelopes)
        self.assertEqual(
            {k: v.output for k, v in eager.groups.items()},
            {k: v.output for k, v in lazy.groups.items()},
        )
        self.assertEqual(eager.rejected_partials, lazy.rejected_partials)
        self.assertEqual(eager.converted_partials, lazy.converted_partials)


class MidflightRetryTests(unittest.TestCase):
    def _envelopes(self, **kw):
        return [
            # attempt 1 under the old rule set, then a retry under the new set
            cf_v1_rich(4, 3, 10, group="g", host="w1", shard="7", attempt=1),
            cf_v2(2, 1, 10, group="g", host="w1", shard="7", attempt=2, **kw),
            cf_v2(1, 2, 6, group="g", host="w2", shard="3", attempt=1),
        ]

    def test_newer_attempt_supersedes_legacy_attempt(self):
        result = LayeredMergePlanner(MODE_LAZY).plan(self._envelopes())
        actions = [d.action for d in result.decisions]
        self.assertIn("superseded", actions)
        self.assertNotIn("converted_at_merge", actions)
        # attempt2 (matched=2) + w2 (matched=1) = 3; the legacy 4 never merges
        self.assertEqual(result.groups["g"].output, 3)
        self.assertEqual(result.duplicate_partials, 1)
        self.assertEqual(result.rejected_partials, 0)

    def test_stale_attempt_after_winner_is_dropped(self):
        envelopes = list(reversed(self._envelopes()))
        result = LayeredMergePlanner(MODE_LAZY).plan(envelopes)
        self.assertEqual(result.groups["g"].output, 3)
        self.assertTrue(
            any(d.action == "supersede" for d in result.decisions)
        )

    def test_identical_retry_is_idempotent(self):
        dup = cf_v2(2, 1, 10, group="g", host="w1", shard="7", attempt=2)
        envelopes = self._envelopes() + [dup]
        result = LayeredMergePlanner(MODE_LAZY).plan(envelopes)
        self.assertEqual(result.groups["g"].output, 3)
        self.assertTrue(any(d.action == "dedupe" for d in result.decisions))

    def test_conflicting_same_attempt_envelopes_are_rejected(self):
        # same identity + attempt, but different state: cannot guess which wins
        bad = cf_v2(9, 0, 10, group="g", host="w1", shard="7", attempt=2)
        envelopes = self._envelopes() + [bad]
        result = LayeredMergePlanner(MODE_LAZY).plan(envelopes)
        self.assertTrue(
            any(r.reason == "conflicting_attempt" for r in result.rejected)
        )
        self.assertEqual(result.groups["g"].needs_recompute, True)


class MissingFieldFallbackTests(unittest.TestCase):
    def test_thin_count_filter_eq_is_rejected_not_naively_merged(self):
        envelopes = [
            cf_v1_thin(4, 10, group="g", host="old", shard="0"),
            cf_v2(1, 2, 6, group="g", host="new", shard="1"),
        ]
        for mode in (MODE_EAGER, MODE_LAZY):
            with self.subTest(mode=mode):
                result = LayeredMergePlanner(mode).plan(envelopes)
                grp = result.groups["g"]
                self.assertTrue(grp.needs_recompute)
                # native evidence retained: output is partial, not poisoned
                self.assertEqual(grp.output, 1)
                self.assertEqual(grp.fallback_rows, 10)
                self.assertEqual(grp.retained_rows, 6)
                self.assertEqual(result.rejected_partials, 1)
                self.assertEqual(result.recompute_groups, 1)

    def test_thin_minmax_rejected_rich_minmax_accepted(self):
        good = mm_v1_rich(
            -math.inf, math.inf, -5.0, 9.0, 7,
            group="g", host="old-a", shard="0",
        )
        bad = mm_v1_thin(-math.inf, 4.0, group="g", host="old-b", shard="1")
        native = mm_v2(2.0, 3.0, 2, group="g", host="new", shard="2")
        result = LayeredMergePlanner(MODE_LAZY).plan([good, bad, native])
        grp = result.groups["g"]
        self.assertTrue(grp.needs_recompute)
        # converted rich legacy (-5,9) merged with native (2,3)
        self.assertEqual(grp.output, {"min": -5.0, "max": 9.0})
        self.assertEqual(grp.fallback_rows, 8)
        reasons = {r.reason for r in result.rejected}
        self.assertIn("missing_fields", reasons)

    def test_fully_rejected_group_still_appears_with_scoped_fallback(self):
        # a group whose only evidence is unusable: no invented output,
        # but the group and its row range are reported
        envelopes = [cf_v1_thin(4, 10, group="orphan", host="old", shard="0")]
        result = LayeredMergePlanner(MODE_LAZY).plan(envelopes)
        self.assertIn("orphan", result.groups)
        grp = result.groups["orphan"]
        self.assertIsNone(grp.output)
        self.assertTrue(grp.needs_recompute)
        self.assertEqual(grp.fallback_rows, 10)  # scoped at group level
        self.assertEqual(result.fallback_rows, 10)
        self.assertEqual(result.recompute_groups, 1)

    def test_fallback_scope_counts_rows_partials_and_groups(self):
        envelopes = [
            cf_v1_thin(4, 10, group="g1", host="h", shard="0"),
            cf_v1_thin(2, 5, group="g1", host="h", shard="1"),
            cf_v1_thin(3, 7, group="g2", host="h", shard="2"),
            cf_v2(1, 1, 4, group="g3", host="h", shard="3"),
        ]
        result = LayeredMergePlanner(MODE_LAZY).plan(envelopes)
        self.assertEqual(result.rejected_partials, 3)
        self.assertEqual(result.recompute_groups, 2)
        self.assertEqual(result.fallback_rows, 22)
        self.assertFalse(result.groups["g3"].needs_recompute)

    def test_unknown_codec_envelope_rejected_without_killing_planner(self):
        good = cf_v2(1, 1, 4, group="g", host="h", shard="0")
        bad = b"AG1" + bytes([1]) + b"\x00\x00\x00\x10" + b"{}" + b"junk"
        result = LayeredMergePlanner(MODE_LAZY).plan([good, bad])
        self.assertEqual(result.groups["g"].output, 1)
        self.assertEqual(result.rejected_partials, 1)
        self.assertEqual(result.rejected[0].reason, "bad_envelope")


class IdentityTests(unittest.TestCase):
    def test_different_expressions_under_same_group_key_not_merged(self):
        envelopes = [
            cf_v2(1, 1, 4, group="g", host="h", shard="0"),
            make_envelope_min_neq(),
        ]
        result = LayeredMergePlanner(MODE_LAZY).plan(envelopes)
        self.assertTrue(result.groups["g"].needs_recompute)
        self.assertTrue(
            any(r.reason == "identity_mismatch" for r in result.rejected)
        )


def make_envelope_min_neq():
    return build_envelope(
        agg="count_filter",
        codec="count_filter:v2",
        rule_set_seq=2,
        expr_fingerprint="ne:status",  # different predicate, same group
        group_key="g",
        state={"seen": 4, "matched": 2, "n_null": 1},
        rows=4,
        host="h",
        shard="9",
    )


if __name__ == "__main__":
    unittest.main()
