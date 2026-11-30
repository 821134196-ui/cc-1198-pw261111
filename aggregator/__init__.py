"""Version-tolerant aggregation intermediate-state merge framework.

Public API:
    encode_envelope / decode_envelope  -- versioned wire encoding
    CURRENT_RULE_SEQ                    -- rule-set sequence the planner targets
    LayeredMergePlanner                 -- layered planner (eager / lazy conversion)
    Decision, MergeResult, RejectedItem -- result records
"""
from .encoding import (
    MAGIC,
    SCHEMA_VERSION,
    EnvelopeError,
    encode_envelope,
    decode_envelope,
)
from .rules import CURRENT_RULE_SEQ, RuleError, conversion_spec, convert_state
from .state import STATE_CODECS, StateCodecError, merge_state
from .planner import (
    LayeredMergePlanner,
    Decision,
    RejectedItem,
    MergeResult,
    GroupResult,
)

__all__ = [
    "MAGIC",
    "SCHEMA_VERSION",
    "EnvelopeError",
    "encode_envelope",
    "decode_envelope",
    "CURRENT_RULE_SEQ",
    "RuleError",
    "conversion_spec",
    "convert_state",
    "STATE_CODECS",
    "StateCodecError",
    "merge_state",
    "LayeredMergePlanner",
    "Decision",
    "RejectedItem",
    "MergeResult",
    "GroupResult",
]
