import math
import unittest

from aggregator.rules import (
    CURRENT_RULE_SEQ,
    RuleError,
    conversion_spec,
    convert_state,
    parse_fingerprint,
)


class RuleRegistryTests(unittest.TestCase):
    def test_fingerprint_stable_across_rule_sets(self):
        old = conversion_spec("count_filter", "eq:status", 1, CURRENT_RULE_SEQ)
        self.assertEqual(parse_fingerprint("eq:status"), ("eq", "status"))
        self.assertEqual(old.kind, "convertible")
        self.assertEqual(old.required_fields, ("n_null",))

    def test_unknown_operator_rejected(self):
        with self.assertRaises(RuleError):
            conversion_spec("count_filter", "regex:status", 1, 2)

    def test_future_rule_set_rejected(self):
        with self.assertRaises(RuleError):
            conversion_spec("sum", "sum:amount", 3, 2)

    def test_bad_fingerprint(self):
        with self.assertRaises(RuleError):
            parse_fingerprint("no-operator")


class CountFilterConversionTests(unittest.TestCase):
    def test_eq_legacy_null_matches_is_subtracted(self):
        # legacy: 10 seen, 4 matched, of which 3 were NULL rows
        spec = conversion_spec("count_filter", "eq:status", 1, 2)
        state = {"seen": 10, "matched": 4, "n_null": 3}
        converted, missing = convert_state(spec, state)
        self.assertEqual(missing, [])
        self.assertEqual(converted["matched"], 1)
        self.assertEqual(converted["seen"], 10)
        self.assertEqual(converted["n_null"], 3)

    def test_eq_legacy_naive_merge_would_overcount(self):
        # demonstrate the wrong result a naive (rule-agnostic) merge yields:
        # legacy eq partial says matched=4, current partial says matched=1;
        # naive sum = 5 while correct converted merge = 1 + 1 = 2
        spec = conversion_spec("count_filter", "eq:status", 1, 2)
        legacy = {"seen": 10, "matched": 4, "n_null": 3}
        current = {"seen": 6, "matched": 1, "n_null": 2}
        naive = legacy["matched"] + current["matched"]
        converted, _ = convert_state(spec, legacy)
        correct = converted["matched"] + current["matched"]
        self.assertEqual(naive, 5)
        self.assertEqual(correct, 2)
        self.assertNotEqual(naive, correct)

    def test_eq_thin_payload_missing_n_null_is_rejectable_not_guessable(self):
        spec = conversion_spec("count_filter", "eq:status", 1, 2)
        thin = {"seen": 10, "matched": 4, "n_null": None}
        _converted, missing = convert_state(spec, thin)
        self.assertEqual(missing, ["n_null"])

    def test_ne_equivalent_no_conversion_cost(self):
        spec = conversion_spec("count_filter", "ne:status", 1, 2)
        self.assertEqual(spec.kind, "equivalent")
        state = {"seen": 10, "matched": 7, "n_null": None}
        converted, missing = convert_state(spec, state)
        self.assertIs(converted, state)
        self.assertEqual(missing, [])

    def test_corrupt_state_rejected(self):
        spec = conversion_spec("count_filter", "eq:status", 1, 2)
        with self.assertRaises(RuleError):
            spec.convert({"seen": 5, "matched": 1, "n_null": 4})


class MinmaxConversionTests(unittest.TestCase):
    def test_rich_legacy_extrema_rewritten_to_nonnull_view(self):
        spec = conversion_spec("minmax", "minmax:price", 1, 2)
        self.assertEqual(spec.kind, "convertible")
        legacy = {
            "min": -math.inf,
            "max": math.inf,
            "nn_min": -5.0,
            "nn_max": 9.0,
            "n_nonnull": 7,
        }
        converted, missing = convert_state(spec, legacy)
        self.assertEqual(missing, [])
        self.assertEqual(converted["min"], -5.0)
        self.assertEqual(converted["max"], 9.0)

    def test_thin_legacy_cannot_recover_nonnull_view(self):
        spec = conversion_spec("minmax", "minmax:price", 1, 2)
        thin = {
            "min": -math.inf,
            "max": 4.0,
            "nn_min": None,
            "nn_max": None,
            "n_nonnull": None,
        }
        _converted, missing = convert_state(spec, thin)
        self.assertEqual(set(missing), {"nn_min", "nn_max", "n_nonnull"})

    def test_no_nulls_rich_legacy_extrema_unchanged(self):
        spec = conversion_spec("minmax", "minmax:price", 1, 2)
        legacy = {
            "min": 1.0,
            "max": 8.0,
            "nn_min": 1.0,
            "nn_max": 8.0,
            "n_nonnull": 4,
        }
        converted, _ = convert_state(spec, legacy)
        self.assertEqual(converted["min"], 1.0)
        self.assertEqual(converted["max"], 8.0)


class SumConversionTests(unittest.TestCase):
    def test_sum_equivalent_across_versions(self):
        spec = conversion_spec("sum", "sum:amount", 1, 2)
        self.assertEqual(spec.kind, "equivalent")
        state = {"total": 123.0}
        converted, missing = convert_state(spec, state)
        self.assertIs(converted, state)
        self.assertEqual(missing, [])


if __name__ == "__main__":
    unittest.main()
