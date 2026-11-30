"""Per-aggregation state codecs and commutative merge primitives.

Each aggregation has one *canonical internal representation* (a plain dict);
wire payloads of every supported codec version decode into that
representation.  Fields a legacy codec cannot provide are decoded as
``None`` and the rules layer is responsible for deciding whether the missing
field makes a conversion impossible -- the merge functions themselves never
guess a value for ``None``.

Merge functions are associative and commutative so that partial aggregation
results can be combined in any order and retried partials can be folded in
lazily.
"""
from __future__ import annotations

import math
import struct
from typing import Any, Callable

_U32 = struct.Struct(">I")
_U32X2 = struct.Struct(">II")
_U32X3 = struct.Struct(">III")
_F64 = struct.Struct(">d")
_INF = math.inf


class StateCodecError(ValueError):
    """Raised on truncated payloads or unknown codec ids."""


# ---------------------------------------------------------------------------
# count_filter
#
# Canonical state: {"seen": int, "matched": int, "n_null": int | None}
# n_null is None when the producer's payload did not record null counts.
# ---------------------------------------------------------------------------
def _cf_v1_thin_decode(buf: bytes) -> dict:
    if len(buf) != 8:
        raise StateCodecError("count_filter:v1:thin expects 8 bytes")
    seen, matched = _U32X2.unpack(buf)
    return {"seen": seen, "matched": matched, "n_null": None}


def _cf_v1_thin_encode(state: dict) -> bytes:
    return _U32.pack(state["seen"]) + _U32.pack(state["matched"])


def _cf_v2_decode(buf: bytes) -> dict:
    if len(buf) != 12:
        raise StateCodecError("count_filter v2 expects 12 bytes")
    seen, matched, n_null = _U32X3.unpack(buf)
    return {"seen": seen, "matched": matched, "n_null": n_null}


def _cf_v2_encode(state: dict) -> bytes:
    n_null = state["n_null"]
    if n_null is None:
        # v2 always carries n_null; absence is only legal from legacy payloads.
        raise StateCodecError("count_filter v2 requires n_null")
    return (
        _U32.pack(state["seen"])
        + _U32.pack(state["matched"])
        + _U32.pack(n_null)
    )


# ---------------------------------------------------------------------------
# minmax
#
# Canonical state:
#   {"min": float|None, "max": float|None,
#    "nn_min": float|None, "nn_max": float|None,
#    "n_nonnull": int|None}
#
# min/max are the producer's primary extrema; nn_* are the non-null-only
# extrema. Under rule set 2 the two views coincide (nulls are skipped).
# Legacy "thin" payloads carry neither the non-null view nor its count.
# ---------------------------------------------------------------------------
def _mm_v1_thin_decode(buf: bytes) -> dict:
    if len(buf) != 16:
        raise StateCodecError("minmax:v1:thin expects 16 bytes")
    lo, hi = struct.unpack(">dd", buf)
    return {
        "min": lo,
        "max": hi,
        "nn_min": None,
        "nn_max": None,
        "n_nonnull": None,
    }


def _mm_v1_thin_encode(state: dict) -> bytes:
    return _F64.pack(state["min"]) + _F64.pack(state["max"])


def _mm_v1_rich_decode(buf: bytes) -> dict:
    if len(buf) != 36:
        raise StateCodecError("minmax:v1:rich expects 36 bytes")
    lo, hi, nn_lo, nn_hi, n = struct.unpack(">ddddI", buf)
    return {
        "min": lo,
        "max": hi,
        "nn_min": nn_lo,
        "nn_max": nn_hi,
        "n_nonnull": n,
    }


def _mm_v1_rich_encode(state: dict) -> bytes:
    return struct.pack(
        ">ddddI",
        state["min"],
        state["max"],
        state["nn_min"] if state["nn_min"] is not None else _INF,
        state["nn_max"] if state["nn_max"] is not None else -_INF,
        state["n_nonnull"] or 0,
    )


def _mm_v2_decode(buf: bytes) -> dict:
    # present:  1 byte flag + 2 f64 + 1 u32 = 21 bytes
    # absent:   1 byte flag + 1 u32          = 5 bytes
    if len(buf) not in (5, 21):
        raise StateCodecError("minmax:v2 expects 21 bytes (present) or 5 (absent)")
    present = buf[0]
    if present not in (0, 1):
        raise StateCodecError("minmax:v2 bad presence byte")
    if present:
        lo, hi, n = struct.unpack(">ddI", buf[1:])
    else:
        lo = hi = None
        (n,) = _U32.unpack(buf[1:])    # v2 skips nulls: primary and non-null-only extrema are the same view.
    return {
        "min": lo,
        "max": hi,
        "nn_min": lo,
        "nn_max": hi,
        "n_nonnull": n,
    }


def _mm_v2_encode(state: dict) -> bytes:
    if state["min"] is None:
        return b"\x00" + _U32.pack(state["n_nonnull"] or 0)
    return (
        b"\x01"
        + _F64.pack(state["min"])
        + _F64.pack(state["max"])
        + _U32.pack(state["n_nonnull"] or 0)
    )


# ---------------------------------------------------------------------------
# sum (null-as-zero semantics in both rule sets -- never changed)
# Canonical state: {"total": float}
# ---------------------------------------------------------------------------
def _sum_decode(buf: bytes) -> dict:
    if len(buf) != 8:
        raise StateCodecError("sum payload expects 8 bytes")
    (total,) = _F64.unpack(buf)
    return {"total": total}


def _sum_encode(state: dict) -> bytes:
    return _F64.pack(state["total"])


def _min_optional(a, b):
    return a if b is None else (b if a is None else min(a, b))


def _max_optional(a, b):
    return a if b is None else (b if a is None else max(a, b))


def _merge_count_filter(a: dict, b: dict) -> dict:
    n_null = None
    if a["n_null"] is not None and b["n_null"] is not None:
        n_null = a["n_null"] + b["n_null"]
    return {
        "seen": a["seen"] + b["seen"],
        "matched": a["matched"] + b["matched"],
        "n_null": n_null,
    }


def _merge_minmax(a: dict, b: dict) -> dict:
    n_nonnull = None
    if a["n_nonnull"] is not None and b["n_nonnull"] is not None:
        n_nonnull = a["n_nonnull"] + b["n_nonnull"]
    return {
        "min": _min_optional(a["min"], b["min"]),
        "max": _max_optional(a["max"], b["max"]),
        "nn_min": _min_optional(a["nn_min"], b["nn_min"]),
        "nn_max": _max_optional(a["nn_max"], b["nn_max"]),
        "n_nonnull": n_nonnull,
    }


def _merge_sum(a: dict, b: dict) -> dict:
    return {"total": a["total"] + b["total"]}


# codec id -> (decode, encode). Encode is used by the benchmark and tests.
STATE_CODECS: dict[str, tuple[Callable[[bytes], dict], Callable[[dict], bytes]]] = {
    "count_filter:v1:thin": (_cf_v1_thin_decode, _cf_v1_thin_encode),
    "count_filter:v1:rich": (_cf_v2_decode, _cf_v2_encode),
    "count_filter:v2": (_cf_v2_decode, _cf_v2_encode),
    "minmax:v1:thin": (_mm_v1_thin_decode, _mm_v1_thin_encode),
    "minmax:v1:rich": (_mm_v1_rich_decode, _mm_v1_rich_encode),
    "minmax:v2": (_mm_v2_decode, _mm_v2_encode),
    "sum:v1": (_sum_decode, _sum_encode),
    "sum:v2": (_sum_decode, _sum_encode),
}

_MERGERS: dict[str, Callable[[dict, dict], dict]] = {
    "count_filter": _merge_count_filter,
    "minmax": _merge_minmax,
    "sum": _merge_sum,
}

# Native v2 codec id for each aggregation (conversion target).
NATIVE_CODEC: dict[str, str] = {
    "count_filter": "count_filter:v2",
    "minmax": "minmax:v2",
    "sum": "sum:v2",
}


def decode_state(codec_id: str, payload: bytes) -> dict[str, Any]:
    """Decode a versioned payload into canonical internal state."""
    try:
        decode, _ = STATE_CODECS[codec_id]
    except KeyError as exc:
        raise StateCodecError(f"unknown state codec: {codec_id}") from exc
    return decode(payload)


def encode_state(codec_id: str, state: dict[str, Any]) -> bytes:
    """Encode canonical internal state with the given codec."""
    try:
        _, encode = STATE_CODECS[codec_id]
    except KeyError as exc:
        raise StateCodecError(f"unknown state codec: {codec_id}") from exc
    return encode(state)


def merge_state(agg: str, a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    """Commutatively merge two canonical states of the same aggregation."""
    try:
        merger = _MERGERS[agg]
    except KeyError as exc:
        raise StateCodecError(f"unknown aggregation: {agg}") from exc
    return merger(a, b)


def finalize(agg: str, state: dict[str, Any]) -> Any:
    """Project a merged native (rule-set-2) state into the output value."""
    if agg == "count_filter":
        return state["matched"]
    if agg == "sum":
        return state["total"]
    if agg == "minmax":
        return {"min": state["min"], "max": state["max"]}
    raise StateCodecError(f"unknown aggregation: {agg}")
