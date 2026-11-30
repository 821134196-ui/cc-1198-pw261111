"""Versioned binary envelope for aggregation intermediate state.

Wire layout (all integers big-endian):

    offset  size  field
    0       3     magic ``b"AG1"``
    3       1     envelope schema version (uint8)
    4       4     header length N (uint32)
    8       N     header, UTF-8 JSON
    8+N     ...   payload, interpreted by the per-function state codec

The envelope schema version is independent of the *rule-set* sequence carried
in the header: the wire framing can evolve without changing null-handling
semantics and vice versa.

Header (JSON) required keys:
    rule_set_seq   int     rule-set sequence the producer compiled against
    agg            str     aggregation function, e.g. "count_filter"
    expr_fingerprint str   identity of the comparison expression, e.g. "eq:status"
                           (same fingerprint across versions even when the null
                           rule attached to it changed)
    group_key      str     grouping key
    codec          str     payload codec id, e.g. "count_filter:v1:thin"
    rows           int     input rows covered by this partial (fallback weighting)
    producer       dict    {"host": str, "shard": str, "attempt": int}
"""
from __future__ import annotations

import json
import struct
from typing import Any, Mapping

MAGIC = b"AG1"
SCHEMA_VERSION = 1
_HEADER_LEN = struct.Struct(">I")


class EnvelopeError(ValueError):
    """Raised when an envelope cannot be decoded or fails header validation."""


def _validate_header(header: Mapping[str, Any]) -> None:
    required = (
        "rule_set_seq",
        "agg",
        "expr_fingerprint",
        "group_key",
        "codec",
        "rows",
        "producer",
    )
    missing = [k for k in required if k not in header]
    if missing:
        raise EnvelopeError(f"header missing fields: {','.join(missing)}")
    producer = header["producer"]
    if not isinstance(producer, Mapping):
        raise EnvelopeError("header.producer must be an object")
    for k in ("host", "shard", "attempt"):
        if k not in producer:
            raise EnvelopeError(f"header.producer missing field: {k}")
    if not isinstance(header["rule_set_seq"], int) or header["rule_set_seq"] < 1:
        raise EnvelopeError("rule_set_seq must be a positive int")
    if not isinstance(header["rows"], int) or header["rows"] < 0:
        raise EnvelopeError("rows must be a non-negative int")


def encode_envelope(header: Mapping[str, Any], payload: bytes) -> bytes:
    """Encode a validated header and codec payload into wire bytes."""
    _validate_header(header)
    if not isinstance(payload, (bytes, bytearray)):
        raise EnvelopeError("payload must be bytes")
    header_bytes = json.dumps(header, separators=(",", ":"), sort_keys=True).encode(
        "utf-8"
    )
    if len(header_bytes) > 0xFFFFFFFF:
        raise EnvelopeError("header too large")
    return (
        MAGIC
        + bytes([SCHEMA_VERSION])
        + _HEADER_LEN.pack(len(header_bytes))
        + header_bytes
        + bytes(payload)
    )


def decode_envelope(raw: bytes) -> tuple[dict, bytes]:
    """Decode wire bytes into ``(header, payload_bytes)``.

    Only envelope framing is validated here; payload decoding is delegated to
    the state codec registry so an unknown payload codec is rejected at the
    planner boundary rather than inside the transport layer.
    """
    if not isinstance(raw, (bytes, bytearray)):
        raise EnvelopeError("envelope must be bytes")
    if len(raw) < 8 or bytes(raw[:3]) != MAGIC:
        raise EnvelopeError("bad magic: not an aggregation envelope")
    schema = raw[3]
    if schema != SCHEMA_VERSION:
        raise EnvelopeError(f"unsupported envelope schema version: {schema}")
    n = _HEADER_LEN.unpack_from(raw, 4)[0]
    start = 8
    end = start + n
    if end > len(raw):
        raise EnvelopeError("truncated header")
    try:
        header = json.loads(raw[start:end].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise EnvelopeError(f"invalid header JSON: {exc}") from exc
    if not isinstance(header, dict):
        raise EnvelopeError("header must be a JSON object")
    _validate_header(header)
    return header, bytes(raw[end:])
