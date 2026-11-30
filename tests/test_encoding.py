import math
import unittest

from aggregator.encoding import (
    MAGIC,
    SCHEMA_VERSION,
    EnvelopeError,
    decode_envelope,
    encode_envelope,
)
from aggregator.state import STATE_CODECS, decode_state, encode_state, merge_state


class StateCodecTests(unittest.TestCase):
    def test_round_trip_every_codec(self):
        samples = {
            "count_filter:v1:thin": {"seen": 10, "matched": 4, "n_null": None},
            "count_filter:v1:rich": {"seen": 10, "matched": 4, "n_null": 3},
            "count_filter:v2": {"seen": 10, "matched": 1, "n_null": 3},
            "minmax:v1:thin": {
                "min": -5.0, "max": 9.0,
                "nn_min": None, "nn_max": None, "n_nonnull": None,
            },
            "minmax:v1:rich": {
                "min": -math.inf,
                "max": math.inf,
                "nn_min": -5.0,
                "nn_max": 9.0,
                "n_nonnull": 7,
            },
            "minmax:v2": {
                "min": -5.0, "max": 9.0,
                "nn_min": -5.0, "nn_max": 9.0, "n_nonnull": 7,
            },
            "minmax:v2:empty": {
                "min": None, "max": None,
                "nn_min": None, "nn_max": None, "n_nonnull": 0,
            },
            "sum:v1": {"total": 42.5},
            "sum:v2": {"total": -1.0},
        }
        for codec_id, state in samples.items():
            with self.subTest(codec=codec_id):
                key = codec_id if codec_id in STATE_CODECS else codec_id.replace(
                    ":empty", ""
                )
                raw = encode_state(key, state)
                decoded = decode_state(key, raw)
                self.assertEqual(decoded, state)

    def test_unknown_codec_rejected(self):
        with self.assertRaises(Exception):
            decode_state("count_filter:v99", b"0000")

    def test_truncated_payload_rejected(self):
        with self.assertRaises(Exception):
            decode_state("count_filter:v2", b"\x00" * 4)

    def test_merge_count_filter_keeps_unknown_n_null(self):
        a = {"seen": 10, "matched": 4, "n_null": None}
        b = {"seen": 5, "matched": 2, "n_null": 1}
        m = merge_state("count_filter", a, b)
        self.assertEqual(m["seen"], 15)
        self.assertEqual(m["matched"], 6)
        self.assertIsNone(m["n_null"])  # never invented

    def test_merge_minmax_commutative(self):
        a = {
            "min": 1.0, "max": 8.0,
            "nn_min": 2.0, "nn_max": 7.0, "n_nonnull": 3,
        }
        b = {
            "min": -math.inf, "max": math.inf,
            "nn_min": 4.0, "nn_max": 5.0, "n_nonnull": 2,
        }
        left = merge_state("minmax", a, b)
        right = merge_state("minmax", b, a)
        self.assertEqual(left, right)
        self.assertEqual(left["nn_min"], 2.0)
        self.assertEqual(left["nn_max"], 7.0)
        self.assertEqual(left["n_nonnull"], 5)


class EnvelopeTests(unittest.TestCase):
    def _header(self, **overrides):
        header = {
            "rule_set_seq": 2,
            "agg": "sum",
            "expr_fingerprint": "sum:amount",
            "group_key": "g1",
            "codec": "sum:v2",
            "rows": 3,
            "producer": {"host": "h", "shard": "s", "attempt": 1},
        }
        header.update(overrides)
        return header

    def test_round_trip(self):
        raw = encode_envelope(self._header(), b"\x00" * 8)
        header, payload = decode_envelope(raw)
        self.assertEqual(header["group_key"], "g1")
        self.assertEqual(payload, b"\x00" * 8)
        self.assertTrue(raw.startswith(MAGIC + bytes([SCHEMA_VERSION])))

    def test_bad_magic(self):
        with self.assertRaises(EnvelopeError):
            decode_envelope(b"XXX" + b"\x00" * 10)

    def test_bad_schema_version(self):
        raw = encode_envelope(self._header(), b"")
        raw = MAGIC + bytes([99]) + raw[4:]
        with self.assertRaises(EnvelopeError):
            decode_envelope(raw)

    def test_truncated_header(self):
        raw = encode_envelope(self._header(), b"")
        with self.assertRaises(EnvelopeError):
            decode_envelope(raw[:-2])

    def test_header_missing_field(self):
        header = self._header()
        del header["producer"]
        with self.assertRaises(EnvelopeError):
            encode_envelope(header, b"")

    def test_future_rule_seq_is_structurally_valid_but_planner_rejects(self):
        # framing accepts it; rule registry must reject later
        raw = encode_envelope(self._header(rule_set_seq=7), b"")
        header, _ = decode_envelope(raw)
        self.assertEqual(header["rule_set_seq"], 7)


if __name__ == "__main__":
    unittest.main()
