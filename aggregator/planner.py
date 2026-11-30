"""Layered merge planner.

Three layers, matching the design in the task:

1. **Ingress / adapter layer** -- every envelope is decoded (framing
   validation then versioned payload decode), validated against the rule
   registry, and deduplicated by producer identity. In ``eager`` mode the
   null-rule conversion also happens here.
2. **Rule-separation layer** -- partials are bucketed per group key and
   split into a *native* lane (current rule set) and a *legacy* lane
   (older rule set). The two lanes never share a merge accumulator until
   every partial in the legacy lane has passed the rule-based conversion
   gate.
3. **Merge layer** -- commutative state merges within lanes, then one
   cross-lane merge. A partial that fails the gate (missing required field,
   incompatible/incomplete rule, future rule set, identity mismatch) is
   rejected into the fallback channel and its group is marked for
   recompute; native evidence is still merged so the fallback can be
   scoped to the rejected row ranges rather than the whole group.

Mid-flight retries are modeled with ``producer.attempt``: the highest
attempt seen for a given ``(host, shard)`` wins, equal attempts are
idempotent duplicates, and every identity carries an ``attempt`` so a
retry produced under a new rule-set version cannot be silently merged
with the old attempt's state.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable

from .encoding import EnvelopeError, decode_envelope
from .rules import (
    CURRENT_RULE_SEQ,
    RuleError,
    conversion_spec,
    convert_state,
)
from .state import (
    StateCodecError,
    decode_state,
    finalize,
    merge_state,
)

MODE_EAGER = "eager"  # convert legacy partials at ingress
MODE_LAZY = "lazy"  # convert legacy partials at merge time


class PlannerError(ValueError):
    """Raised on API misuse (unknown mode, malformed identity tuple)."""


@dataclass(frozen=True)
class Partial:
    """One decoded intermediate-state contribution."""

    group_key: str
    agg: str
    expr_fingerprint: str
    rule_set_seq: int
    codec_id: str
    state: dict[str, Any]
    rows: int
    host: str
    shard: str
    attempt: int
    converted: bool = False

    @property
    def identity(self) -> tuple[str, str]:
        return (self.host, self.shard)

    @property
    def origin(self) -> dict[str, Any]:
        return {"host": self.host, "shard": self.shard, "attempt": self.attempt}


@dataclass(frozen=True)
class RejectedItem:
    """A partial diverted to the fallback/recompute channel."""

    origin: dict[str, Any]
    group_key: str
    reason: str
    detail: str
    rows: int


@dataclass(frozen=True)
class Decision:
    """Audit record describing what happened to one envelope."""

    origin: dict[str, Any]
    group_key: str
    action: str
    detail: str
    rule_set_seq: int
    rows: int


@dataclass
class GroupResult:
    group_key: str
    merged_state: dict[str, Any] | None
    output: Any
    needs_recompute: bool
    retained_rows: int
    fallback_rows: int
    native_partials: int
    legacy_partials: int
    agg: str | None = None
    expr_fingerprint: str | None = None


@dataclass
class MergeResult:
    groups: dict[str, GroupResult]
    decisions: list[Decision] = field(default_factory=list)
    rejected: list[RejectedItem] = field(default_factory=list)

    # ------------------------------------------------------------------
    # fallback scope metrics
    # ------------------------------------------------------------------
    rejected_partials: int = 0
    recompute_groups: int = 0
    fallback_rows: int = 0
    total_groups: int = 0
    total_ingested_rows: int = 0

    # conversion accounting (CPU work done, by layer)
    native_partials: int = 0
    legacy_partials: int = 0
    converted_partials: int = 0  # spec.kind == convertible and converted
    equivalent_legacy_partials: int = 0  # legacy but semantics unchanged
    duplicate_partials: int = 0

    # phase timings in fractional seconds (process CPU time); None if the
    # planner was not asked to measure
    ingress_cpu_s: float | None = None
    merge_cpu_s: float | None = None

    @property
    def total_cpu_s(self) -> float | None:
        if self.ingress_cpu_s is None or self.merge_cpu_s is None:
            return None
        return self.ingress_cpu_s + self.merge_cpu_s

    def summary(self) -> dict[str, Any]:
        return {
            "total_groups": self.total_groups,
            "recompute_groups": self.recompute_groups,
            "native_partials": self.native_partials,
            "legacy_partials": self.legacy_partials,
            "converted_partials": self.converted_partials,
            "equivalent_legacy_partials": self.equivalent_legacy_partials,
            "duplicate_partials": self.duplicate_partials,
            "rejected_partials": self.rejected_partials,
            "fallback_rows": self.fallback_rows,
            "total_ingested_rows": self.total_ingested_rows,
            "ingress_cpu_s": self.ingress_cpu_s,
            "merge_cpu_s": self.merge_cpu_s,
            "total_cpu_s": self.total_cpu_s,
        }


class LayeredMergePlanner:
    """Plans and executes the layered merge of version-mixed partials."""

    def __init__(self, mode: str = MODE_LAZY, target_rule_seq: int = CURRENT_RULE_SEQ):
        if mode not in (MODE_EAGER, MODE_LAZY):
            raise PlannerError(f"unknown mode: {mode!r}")
        self.mode = mode
        self.target_rule_seq = target_rule_seq

    # ------------------------------------------------------------------
    # layer 1: ingress / adapter
    # ------------------------------------------------------------------
    def plan(self, envelopes: Iterable[bytes], measure: bool = False) -> MergeResult:
        time = _require_process_time() if measure else _NullTimer()
        decisions: list[Decision] = []
        rejected: list[RejectedItem] = []

        counters = _Counters()
        # identity -> winning Partial (highest attempt)
        winners: dict[tuple[str, str], Partial] = {}
        # every group touched, including groups whose only evidence was
        # rejected at ingress, so fallback scope is fully attributable
        group_lanes: dict[str, _GroupLanes] = {}

        def reject(partial_or_none, reason: str, detail: str, rows: int) -> None:
            origin = partial_or_none.origin if partial_or_none is not None else {
                "host": "?",
                "shard": "?",
                "attempt": -1,
            }
            group = partial_or_none.group_key if partial_or_none is not None else "?"
            rejected.append(
                RejectedItem(
                    origin=origin,
                    group_key=group,
                    reason=reason,
                    detail=detail,
                    rows=rows,
                )
            )
            counters.rejected += 1
            counters.fallback_rows += rows
            if partial_or_none is not None:
                lanes = group_lanes.setdefault(
                    group, _GroupLanes(self.target_rule_seq, group)
                )
                lanes.needs_recompute = True
                lanes.fallback_rows += rows
                if lanes.agg is None and partial_or_none.agg:
                    lanes.agg = partial_or_none.agg
                    lanes.expr_fingerprint = partial_or_none.expr_fingerprint
            decisions.append(
                Decision(
                    origin=origin,
                    group_key=group,
                    action="reject:" + reason,
                    detail=detail,
                    rule_set_seq=(
                        partial_or_none.rule_set_seq
                        if partial_or_none is not None
                        else -1
                    ),
                    rows=rows,
                )
            )

        with time:
            for raw in envelopes:
                # ---- framing + header validation -----------------------
                try:
                    header, payload = decode_envelope(raw)
                except EnvelopeError as exc:
                    reject(None, "bad_envelope", str(exc), 0)
                    continue

                rows = int(header["rows"])
                origin = dict(header["producer"])
                identity = (origin["host"], origin["shard"])
                attempt = int(origin["attempt"])
                common = dict(
                    group_key=header["group_key"],
                    agg=header["agg"],
                    expr_fingerprint=header["expr_fingerprint"],
                    rule_set_seq=int(header["rule_set_seq"]),
                    codec_id=header["codec"],
                    rows=rows,
                    host=origin["host"],
                    shard=origin["shard"],
                    attempt=attempt,
                )

                def reject_here(reason: str, detail: str) -> None:
                    # construct a lightweight stand-in carrying provenance
                    stub = Partial(state={}, **common)
                    counters.ingested_rows += rows
                    reject(stub, reason, detail, rows)

                # ---- versioned payload decode --------------------------
                try:
                    state = decode_state(header["codec"], payload)
                except StateCodecError as exc:
                    reject_here("bad_codec", str(exc))
                    continue

                # ---- rule registry gate --------------------------------
                try:
                    spec = conversion_spec(
                        header["agg"],
                        header["expr_fingerprint"],
                        int(header["rule_set_seq"]),
                        self.target_rule_seq,
                    )
                except RuleError as exc:
                    reject_here("rule_unsupported", str(exc))
                    continue

                partial = Partial(state=state, **common)

                # ---- idempotent retry / dedupe by producer identity ----
                prior = winners.get(identity)
                if prior is not None:
                    if attempt == prior.attempt:
                        # Equal attempt: only safe as an exact duplicate.
                        if (
                            prior.group_key == partial.group_key
                            and prior.rule_set_seq == partial.rule_set_seq
                            and prior.codec_id == partial.codec_id
                            and prior.state == partial.state
                        ):
                            counters.duplicates += 1
                            counters.ingested_rows += rows
                            decisions.append(
                                Decision(
                                    origin=partial.origin,
                                    group_key=partial.group_key,
                                    action="dedupe",
                                    detail="identical retry envelope, attempt "
                                    f"{attempt}",
                                    rule_set_seq=partial.rule_set_seq,
                                    rows=rows,
                                )
                            )
                            continue
                        reject_here(
                            "conflicting_attempt",
                            f"two different envelopes share attempt {attempt}",
                        )
                        continue
                    if attempt < prior.attempt:
                        # stale attempt from a mid-flight retry: drop, do not
                        # merge its (possibly older-semantics) state
                        counters.duplicates += 1
                        counters.ingested_rows += rows
                        decisions.append(
                            Decision(
                                origin=partial.origin,
                                group_key=partial.group_key,
                                action="supersede",
                                detail=f"attempt {attempt} < current {prior.attempt}",
                                rule_set_seq=partial.rule_set_seq,
                                rows=rows,
                            )
                        )
                        continue
                    # newer attempt supersedes the old winner
                    counters.duplicates += 1
                    decisions.append(
                        Decision(
                            origin=prior.origin,
                            group_key=prior.group_key,
                            action="superseded",
                            detail=f"replaced by attempt {attempt}",
                            rule_set_seq=prior.rule_set_seq,
                            rows=prior.rows,
                        )
                    )

                # ---- conversion gate (eager mode converts here) --------
                if partial.rule_set_seq == self.target_rule_seq:
                    counters.native += 1
                    lane_action = "native"
                else:
                    counters.legacy += 1
                    missing = [
                        f
                        for f in spec.required_fields
                        if partial.state.get(f) is None
                    ]
                    if missing:
                        reject_here(
                            "missing_fields",
                            f"rule {spec.kind} needs {spec.required_fields}, "
                            f"missing {missing}; cannot derive new null semantics",
                        )
                        continue
                    if spec.kind == "equivalent":
                        counters.equivalent += 1
                        lane_action = "legacy_equivalent"
                        if self.mode == MODE_EAGER:
                            partial = Partial(
                                state=spec.convert(partial.state),
                                converted=True,
                                **common,
                            )
                    else:  # convertible
                        if self.mode == MODE_EAGER:
                            partial = Partial(
                                state=spec.convert(partial.state),
                                converted=True,
                                **common,
                            )
                            counters.converted += 1
                            lane_action = "converted_at_ingress"
                        else:
                            lane_action = "legacy_pending_conversion"

                counters.ingested_rows += rows
                winners[identity] = partial
                decisions.append(
                    Decision(
                        origin=partial.origin,
                        group_key=partial.group_key,
                        action=lane_action,
                        detail=spec.reason,
                        rule_set_seq=partial.rule_set_seq,
                        rows=rows,
                    )
                )

        # ----------------------------------------------------------------
        # layers 2+3: rule separation and merge, per group. group_lanes was
        # also populated by ingress rejections so fully-rejected groups
        # appear in the result with needs_recompute=True.
        # ----------------------------------------------------------------
        with time:
            for partial in winners.values():
                lanes = group_lanes.setdefault(
                    partial.group_key,
                    _GroupLanes(self.target_rule_seq, partial.group_key),
                )
                if lanes.agg is None:
                    lanes.agg = partial.agg
                    lanes.expr_fingerprint = partial.expr_fingerprint
                elif (
                    lanes.agg != partial.agg
                    or lanes.expr_fingerprint != partial.expr_fingerprint
                ):
                    # Same group key, different expression: merging would
                    # combine states computed from different predicates.
                    reject(
                        partial,
                        "identity_mismatch",
                        f"group already holds {lanes.agg}/{lanes.expr_fingerprint}, "
                        f"got {partial.agg}/{partial.expr_fingerprint}",
                        partial.rows,
                    )
                    lanes.needs_recompute = True
                    continue
                lanes.add(partial)

            result_groups: dict[str, GroupResult] = {}
            for group_key, lanes in sorted(group_lanes.items()):
                grp = self._merge_lanes(lanes, decisions, counters)
                result_groups[group_key] = grp

        result = MergeResult(
            groups=result_groups,
            decisions=decisions,
            rejected=rejected,
            rejected_partials=counters.rejected,
            recompute_groups=counters.recompute_groups,
            fallback_rows=counters.fallback_rows,
            total_groups=len(result_groups),
            total_ingested_rows=counters.ingested_rows,
            native_partials=counters.native,
            legacy_partials=counters.legacy,
            converted_partials=counters.converted,
            equivalent_legacy_partials=counters.equivalent,
            duplicate_partials=counters.duplicates,
            ingress_cpu_s=time.elapsed(0),
            merge_cpu_s=time.elapsed(1),
        )
        return result

    # ------------------------------------------------------------------
    # layer 3 internals
    # ------------------------------------------------------------------
    def _merge_lanes(
        self,
        lanes: "_GroupLanes",
        decisions: list[Decision],
        counters: "_Counters",
    ) -> GroupResult:
        if lanes.agg is None:
            # every contributing envelope was rejected at ingress: the group
            # exists only to scope the fallback to its row ranges
            if lanes.needs_recompute:
                counters.recompute_groups += 1
            return GroupResult(
                group_key=lanes.group_key,
                merged_state=None,
                output=None,
                needs_recompute=True,
                retained_rows=0,
                fallback_rows=lanes.fallback_rows,
                native_partials=0,
                legacy_partials=0,
                agg=None,
                expr_fingerprint=None,
            )
        agg = lanes.agg
        native_acc: dict[str, Any] | None = None
        legacy_acc: dict[str, Any] | None = None
        fallback_rows = lanes.fallback_rows  # ingress-layer rejections
        retained_rows = 0
        n_native = 0
        n_legacy = 0

        for partial in lanes.native:
            native_acc = (
                partial.state
                if native_acc is None
                else merge_state(agg, native_acc, partial.state)
            )
            retained_rows += partial.rows
            n_native += 1

        for partial in lanes.legacy:
            spec = conversion_spec(
                agg,
                partial.expr_fingerprint,
                partial.rule_set_seq,
                self.target_rule_seq,
            )
            missing = [
                f for f in spec.required_fields if partial.state.get(f) is None
            ]
            if missing:
                # Defensive: eager mode rejects at ingress, lazy mode hits
                # this branch. Never merge an under-specified legacy state.
                decisions.append(
                    Decision(
                        origin=partial.origin,
                        group_key=partial.group_key,
                        action="reject:missing_fields",
                        detail=f"lazy gate missing {missing} ({spec.reason})",
                        rule_set_seq=partial.rule_set_seq,
                        rows=partial.rows,
                    )
                )
                counters.rejected += 1
                counters.fallback_rows += partial.rows
                fallback_rows += partial.rows
                lanes.fallback_rows += partial.rows
                lanes.needs_recompute = True
                continue

            if partial.converted:
                # eager mode already applied the conversion at ingress
                converted = partial.state
                decisions.append(
                    Decision(
                        origin=partial.origin,
                        group_key=partial.group_key,
                        action="merged_preconverted",
                        detail=spec.reason,
                        rule_set_seq=partial.rule_set_seq,
                        rows=partial.rows,
                    )
                )
            elif spec.kind == "convertible" and self.mode == MODE_LAZY:
                converted = spec.convert(partial.state)
                counters.converted += 1
                decisions.append(
                    Decision(
                        origin=partial.origin,
                        group_key=partial.group_key,
                        action="converted_at_merge",
                        detail=spec.reason,
                        rule_set_seq=partial.rule_set_seq,
                        rows=partial.rows,
                    )
                )
            else:
                converted = spec.convert(partial.state)  # identity for equivalent
                decisions.append(
                    Decision(
                        origin=partial.origin,
                        group_key=partial.group_key,
                        action="merged_legacy",
                        detail=spec.reason,
                        rule_set_seq=partial.rule_set_seq,
                        rows=partial.rows,
                    )
                )

            legacy_acc = (
                converted
                if legacy_acc is None
                else merge_state(agg, legacy_acc, converted)
            )
            retained_rows += partial.rows
            n_legacy += 1

        merged: dict[str, Any] | None
        if native_acc is not None and legacy_acc is not None:
            merged = merge_state(agg, native_acc, legacy_acc)
        else:
            merged = native_acc if native_acc is not None else legacy_acc

        if lanes.needs_recompute:
            counters.recompute_groups += 1

        output = finalize(agg, merged) if merged is not None else None
        return GroupResult(
            group_key=lanes.group_key,
            merged_state=merged,
            output=output,
            needs_recompute=lanes.needs_recompute,
            retained_rows=retained_rows,
            fallback_rows=fallback_rows,
            native_partials=n_native,
            legacy_partials=n_legacy,
            agg=agg,
            expr_fingerprint=lanes.expr_fingerprint,
        )


# ---------------------------------------------------------------------------
# internal helpers
# ---------------------------------------------------------------------------
@dataclass
class _GroupLanes:
    target_rule_seq: int
    group_key: str = ""
    agg: str | None = None
    expr_fingerprint: str | None = None
    native: list[Partial] = field(default_factory=list)
    legacy: list[Partial] = field(default_factory=list)
    needs_recompute: bool = False
    fallback_rows: int = 0

    def add(self, partial: Partial) -> None:
        self.group_key = partial.group_key
        if partial.rule_set_seq == self.target_rule_seq:
            self.native.append(partial)
        else:
            self.legacy.append(partial)


@dataclass
class _Counters:
    native: int = 0
    legacy: int = 0
    converted: int = 0
    equivalent: int = 0
    duplicates: int = 0
    rejected: int = 0
    fallback_rows: int = 0
    ingested_rows: int = 0
    recompute_groups: int = 0


class _NullTimer:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def elapsed(self, _idx: int) -> None:
        return None


def _require_process_time():
    import time

    class _Timer:
        def __init__(self):
            self._marks: list[float] = []

        def __enter__(self):
            self._marks.append(time.process_time())
            return self

        def __exit__(self, *exc):
            self._marks.append(time.process_time())
            return False

        def elapsed(self, idx: int) -> float:
            # marks: [ingress_start, ingress_end, merge_start, merge_end]
            start = self._marks[idx * 2]
            end = self._marks[idx * 2 + 1]
            return end - start

    return _Timer()
