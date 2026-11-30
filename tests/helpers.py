"""Helpers for building producer envelopes in tests and benchmarks."""
from __future__ import annotations

from typing import Any

from aggregator.encoding import encode_envelope
from aggregator.state import encode_state


def build_envelope(
    *,
    agg: str,
    codec: str,
    rule_set_seq: int,
    expr_fingerprint: str,
    group_key: str,
    state: dict[str, Any],
    rows: int,
    host: str,
    shard: str,
    attempt: int = 1,
) -> bytes:
    payload = encode_state(codec, state)
    header = {
        "rule_set_seq": rule_set_seq,
        "agg": agg,
        "expr_fingerprint": expr_fingerprint,
        "group_key": group_key,
        "codec": codec,
        "rows": rows,
        "producer": {"host": host, "shard": shard, "attempt": attempt},
    }
    return encode_envelope(header, payload)
