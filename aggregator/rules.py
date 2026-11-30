"""Rule-set registry and null-rule conversions.

Two rule sets are modeled:

* sequence 1 (legacy):
    count_filter ``eq``  -- NULL rows match (``NULL == x`` treated as true)
    count_filter ``ne``  -- NULL rows do not match
    minmax              -- NULL is treated as an extreme value
                           (-infinity for min, +infinity for max)
    sum                 -- NULL contributes zero
* sequence 2 (current, :data:`CURRENT_RULE_SEQ`):
    count_filter (all)  -- NULL never matches, nulls are counted separately
    minmax              -- NULL rows are skipped; extrema cover non-null rows
    sum                 -- NULL contributes zero (unchanged)

A comparison expression keeps the same fingerprint across rule sets (e.g.
``"eq:status"``); only the null rule attached to that fingerprint changes.
The planner therefore keys conversions on ``(aggregation, operator,
from_seq, to_seq)`` rather than on the fingerprint string alone.

Conversion outcomes:

``equivalent``  -- semantics did not change; the state is reused as-is and
                   no per-partial conversion CPU is spent.
``convertible`` -- semantics changed but the legacy state carries enough
                   information to recompute the new semantics exactly.
``incompatible``-- semantics changed and required fields are absent from the
                   legacy payload; the partial must be rejected and the
                   affected groups recomputed (fallback), never guessed.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

CURRENT_RULE_SEQ = 2
LEGACY_RULE_SEQ = 1


class RuleError(ValueError):
    """Raised on unknown rule sequences, operators or malformed state."""


@dataclass(frozen=True)
class ConversionSpec:
    agg: str
    op: str
    from_seq: int
    to_seq: int
    kind: str  # "equivalent" | "convertible" | "incompatible"
    required_fields: tuple[str, ...]
    reason: str
    _convert: Callable[[dict[str, Any]], dict[str, Any]] | None = None

    def convert(self, state: dict[str, Any]) -> dict[str, Any]:
        """Apply the numeric transformation; call after field validation."""
        if self._convert is None:
            return state
        return self._convert(state)


def parse_fingerprint(expr_fingerprint: str) -> tuple[str, str]:
    """Split ``"op:column"`` into its parts."""
    parts = expr_fingerprint.split(":", 1)
    if len(parts) != 2 or not parts[0] or not parts[1]:
        raise RuleError(f"malformed expression fingerprint: {expr_fingerprint!r}")
    return parts[0], parts[1]


def _identity(state: dict[str, Any]) -> dict[str, Any]:
    return state


def _cf_eq_1_to_2(state: dict[str, Any]) -> dict[str, Any]:
    # Legacy eq counted NULL rows as matches; current semantics exclude them.
    n_null = state["n_null"]
    matched = state["matched"]
    if n_null > matched:
        raise RuleError(
            f"corrupt count_filter state: n_null={n_null} > matched={matched}"
        )
    return {**state, "matched": matched - n_null}


def _minmax_1_to_2(state: dict[str, Any]) -> dict[str, Any]:
    # Legacy primary extrema may be +/- infinity from NULL rows; the current
    # extrema are exactly the non-null-only view the rich payload recorded.
    return {
        **state,
        "min": state["nn_min"],
        "max": state["nn_max"],
    }


# (agg, op, from_seq, to_seq) -> ConversionSpec
_SPECS: dict[tuple[str, str, int, int], ConversionSpec] = {}


def _register(spec: ConversionSpec) -> None:
    _SPECS[(spec.agg, spec.op, spec.from_seq, spec.to_seq)] = spec


def _register_same_seq(agg: str, op: str, seq: int) -> None:
    _register(
        ConversionSpec(
            agg=agg,
            op=op,
            from_seq=seq,
            to_seq=seq,
            kind="equivalent",
            required_fields=(),
            reason="same rule-set sequence; no conversion",
            _convert=_identity,
        )
    )


# --- count_filter -----------------------------------------------------------
for _op in ("eq", "ne", "gt", "lt", "ge", "le"):
    _register_same_seq("count_filter", _op, 1)
    _register_same_seq("count_filter", _op, 2)

_register(
    ConversionSpec(
        agg="count_filter",
        op="eq",
        from_seq=1,
        to_seq=2,
        kind="convertible",
        required_fields=("n_null",),
        reason="legacy eq matched NULL rows; subtract n_null from matched",
        _convert=_cf_eq_1_to_2,
    )
)
for _op in ("ne", "gt", "lt", "ge", "le"):
    _register(
        ConversionSpec(
            agg="count_filter",
            op=_op,
            from_seq=1,
            to_seq=2,
            kind="equivalent",
            required_fields=(),
            reason="NULL was never matched by this operator",
            _convert=_identity,
        )
    )

# --- minmax -----------------------------------------------------------------
_register_same_seq("minmax", "minmax", 1)
_register_same_seq("minmax", "minmax", 2)
_register(
    ConversionSpec(
        agg="minmax",
        op="minmax",
        from_seq=1,
        to_seq=2,
        kind="convertible",
        required_fields=("nn_min", "nn_max", "n_nonnull"),
        reason="replace NULL-contaminated extrema with the non-null-only view",
        _convert=_minmax_1_to_2,
    )
)

# --- sum (null-as-zero in every rule set) -----------------------------------
_register_same_seq("sum", "sum", 1)
_register_same_seq("sum", "sum", 2)
_register(
    ConversionSpec(
        agg="sum",
        op="sum",
        from_seq=1,
        to_seq=2,
        kind="equivalent",
        required_fields=(),
        reason="null-as-zero semantics never changed",
        _convert=_identity,
    )
)


def conversion_spec(
    agg: str, expr_fingerprint: str, from_seq: int, to_seq: int
) -> ConversionSpec:
    """Look up the conversion spec for one partial's provenance.

    Raises :class:`RuleError` when the rule sequences or the operator are
    unknown to this planner -- such partials are rejected at the boundary.
    """
    op, _column = parse_fingerprint(expr_fingerprint)
    if from_seq < 1 or to_seq < 1:
        raise RuleError(f"invalid rule-set sequence: from={from_seq} to={to_seq}")
    if to_seq > CURRENT_RULE_SEQ:
        raise RuleError(
            f"partial built against future rule set seq={from_seq}; "
            f"planner supports up to {CURRENT_RULE_SEQ}"
        )
    key = (agg, op, from_seq, to_seq)
    try:
        return _SPECS[key]
    except KeyError:
        raise RuleError(
            f"no conversion registered for {key} "
            f"(fingerprint={expr_fingerprint!r})"
        ) from None


def convert_state(
    spec: ConversionSpec, state: dict[str, Any]
) -> tuple[dict[str, Any], list[str]]:
    """Validate required fields then apply a conversion spec.

    Returns ``(converted_state, missing_fields)``. When fields are missing
    the state is returned untouched together with the missing field list;
    the caller (planner) turns that into a rule-based rejection instead of
    merging a guessed value.
    """
    missing = [f for f in spec.required_fields if state.get(f) is None]
    if missing:
        return state, missing
    return spec.convert(state), []
