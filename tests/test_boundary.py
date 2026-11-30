import unittest

from aggregator.encoding import EnvelopeError, decode_envelope, encode_envelope
from aggregator.planner import MODE_EAGER, MODE_LAZY, LayeredMergePlanner
from tests.helpers import build_envelope


class BoundaryTests(unittest.TestCase):
    def _header(self, **overrides):
        header = {
            "rule_set_seq": 2,
            "agg": "count_filter",
            "expr_fingerprint": "eq:status",
            "group_key": "g",
            "codec": "count_filter:v2",
            "rows": 4,
            "producer": {"host": "h", "shard": "s", "attempt": 1},
        }
        header.update(overrides)
        return header

    def test_empty_input(self):
        for mode in (MODE_EAGER, MODE_LAZY):
            result = LayeredMergePlanner(mode).plan([])
            self.assertEqual(result.groups, {})
            self.assertEqual(result.rejected_partials, 0)
            self.assertIsNone(result.total_cpu_s)

    def test_future_rule_set_partial_rejected(self):
        env = encode_envelope(
            self._header(rule_set_seq=99), b"\x00" * 12
        )
        result = LayeredMergePlanner(MODE_LAZY).plan([env])
        self.assertEqual(result.rejected[0].reason, "rule_unsupported")
        self.assertTrue(result.groups["g"].needs_recompute)
        self.assertEqual(result.fallback_rows, 4)

    def test_malformed_envelope_does_not_poison_other_groups(self):
        good = build_envelope(
            agg="sum", codec="sum:v2", rule_set_seq=2,
            expr_fingerprint="sum:amount", group_key="ok",
            state={"total": 7.0}, rows=2, host="h", shard="1",
        )
        bad = b"AG1" + bytes([1]) + b"\x00\x00\x00\x05" + b"{bad}"
        result = LayeredMergePlanner(MODE_LAZY).plan([bad, good])
        self.assertEqual(result.groups["ok"].output, 7.0)
        self.assertEqual(result.rejected[0].reason, "bad_envelope")

    def test_truncated_payload_rejected_at_codec_layer(self):
        header = self._header()
        raw = encode_envelope(header, b"\x00\x00")  # too short for v2
        with self.assertRaises(EnvelopeError):
            decode_envelope(b"")
        result = LayeredMergePlanner(MODE_LAZY).plan([raw])
        self.assertEqual(result.rejected[0].reason, "bad_codec")

    def test_attempt_wins_regardless_of_arrival_order(self):
        a1 = build_envelope(
            agg="count_filter", codec="count_filter:v2", rule_set_seq=2,
            expr_fingerprint="eq:status", group_key="g",
            state={"seen": 5, "matched": 4, "n_null": 0},
            rows=5, host="h", shard="s", attempt=1,
        )
        a3 = build_envelope(
            agg="count_filter", codec="count_filter:v2", rule_set_seq=2,
            expr_fingerprint="eq:status", group_key="g",
            state={"seen": 5, "matched": 2, "n_null": 0},
            rows=5, host="h", shard="s", attempt=3,
        )
        a2 = build_envelope(
            agg="count_filter", codec="count_filter:v2", rule_set_seq=2,
            expr_fingerprint="eq:status", group_key="g",
            state={"seen": 5, "matched": 3, "n_null": 0},
            rows=5, host="h", shard="s", attempt=2,
        )
        result = LayeredMergePlanner(MODE_LAZY).plan([a1, a3, a2])
        self.assertEqual(result.groups["g"].output, 2)  # attempt 3 wins
        actions = [d.action for d in result.decisions]
        self.assertEqual(actions.count("supersede"), 1)  # a2 stale

    def test_measurement_populates_cpu_breakdown(self):
        env = build_envelope(
            agg="sum", codec="sum:v2", rule_set_seq=2,
            expr_fingerprint="sum:amount", group_key="g",
            state={"total": 1.0}, rows=1, host="h", shard="s",
        )
        result = LayeredMergePlanner(MODE_LAZY).plan([env], measure=True)
        self.assertIsNotNone(result.ingress_cpu_s)
        self.assertIsNotNone(result.merge_cpu_s)
        self.assertGreaterEqual(result.total_cpu_s, 0.0)

    def test_invalid_mode_rejected(self):
        with self.assertRaises(ValueError):
            LayeredMergePlanner("sideways")


if __name__ == "__main__":
    unittest.main()
