"""Randomized property tests: mode equivalence and fallback accounting."""
from __future__ import annotations

import random
import unittest

from aggregator.planner import MODE_EAGER, MODE_LAZY, LayeredMergePlanner
from tests.helpers import build_envelope

_CF_STATES = [
    # (rule_seq, codec, state, thin?)
    (2, "count_filter:v2", {"seen": 10, "matched": 3, "n_null": 2}, False),
    (1, "count_filter:v1:rich", {"seen": 10, "matched": 5, "n_null": 4}, False),
    (1, "count_filter:v1:thin", {"seen": 10, "matched": 5, "n_null": None}, True),
]
_MM_STATES = [
    (2, "minmax:v2", {"min": 1.0, "max": 9.0, "n_nonnull": 8}, False),
    (
        1, "minmax:v1:rich",
        {
            "min": float("-inf"), "max": float("inf"),
            "nn_min": 1.0, "nn_max": 9.0, "n_nonnull": 8,
        },
        False,
    ),
    (
        1, "minmax:v1:thin",
        {"min": float("-inf"), "max": 9.0},
        True,
    ),
]


class PropertyTests(unittest.TestCase):
    def test_modes_equivalent_and_accounting_conserves(self):
        rng = random.Random(20261201)
        for seed in range(25):
            rng.seed(seed)
            envelopes = []
            thin_rows_expected = {"count_filter": 0, "minmax": 0}
            n_groups = rng.randint(1, 5)
            for i in range(rng.randint(5, 60)):
                agg = rng.choice(("count_filter", "minmax", "sum"))
                group = f"g{rng.randrange(n_groups)}"
                attempt = rng.choice((1, 1, 1, 2, 3))
                if agg == "sum":
                    seq = rng.choice((1, 2))
                    env = build_envelope(
                        agg="sum", codec=f"sum:v{seq}", rule_set_seq=seq,
                        expr_fingerprint="sum:amount", group_key=group,
                        state={"total": rng.uniform(-5, 5)},
                        rows=10, host=f"h{i % 7}", shard=f"s{i}",
                        attempt=attempt,
                    )
                else:
                    states = _CF_STATES if agg == "count_filter" else _MM_STATES
                    seq, codec, state, is_thin = rng.choice(states)
                    if is_thin:
                        thin_rows_expected[agg] += 10
                    env = build_envelope(
                        agg=agg, codec=codec, rule_set_seq=seq,
                        expr_fingerprint=(
                            "eq:status" if agg == "count_filter" else "minmax:price"
                        ),
                        group_key=group, state=state, rows=10,
                        host=f"h{i % 7}", shard=f"s{i}", attempt=attempt,
                    )
                envelopes.append(env)

            eager = LayeredMergePlanner(MODE_EAGER).plan(envelopes)
            lazy = LayeredMergePlanner(MODE_LAZY).plan(envelopes)

            # 1. identical per-group outputs and recompute flags
            self.assertEqual(set(eager.groups), set(lazy.groups))
            for key in eager.groups:
                self.assertEqual(
                    eager.groups[key].output,
                    lazy.groups[key].output,
                    f"seed={seed} group={key}",
                )
                self.assertEqual(
                    eager.groups[key].needs_recompute,
                    lazy.groups[key].needs_recompute,
                )
                self.assertEqual(
                    eager.groups[key].fallback_rows,
                    lazy.groups[key].fallback_rows,
                )

            # 2. identical rejection scope in both modes
            self.assertEqual(
                sorted((r.group_key, r.reason, r.rows) for r in eager.rejected),
                sorted((r.group_key, r.reason, r.rows) for r in lazy.rejected),
            )
            self.assertEqual(eager.fallback_rows, lazy.fallback_rows)

            # 3. fallback row accounting: sum of group fallback rows equals
            #    the global counter (each rejected row counted exactly once)
            self.assertEqual(
                sum(g.fallback_rows for g in eager.groups.values()),
                eager.fallback_rows,
            )

            # 4. every group with a rejection is flagged for recompute
            rejected_groups = {r.group_key for r in eager.rejected}
            for key in rejected_groups:
                self.assertTrue(eager.groups[key].needs_recompute)

    def test_merge_is_order_independent(self):
        rng = random.Random(7)
        base = []
        for i in range(20):
            seq, codec, state, _ = rng.choice(_CF_STATES)
            base.append(
                build_envelope(
                    agg="count_filter", codec=codec, rule_set_seq=seq,
                    expr_fingerprint="eq:status", group_key="g",
                    state=dict(state), rows=10,
                    host=f"h{i}", shard=f"s{i}", attempt=1,
                )
            )
        ref = LayeredMergePlanner(MODE_LAZY).plan(base)
        for order in range(5):
            shuffled = base[:]
            rng.shuffle(shuffled)
            got = LayeredMergePlanner(MODE_LAZY).plan(shuffled)
            self.assertEqual(
                got.groups["g"].output, ref.groups["g"].output, f"order={order}"
            )
            self.assertEqual(
                got.groups["g"].needs_recompute,
                ref.groups["g"].needs_recompute,
            )


if __name__ == "__main__":
    unittest.main()
