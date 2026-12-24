"""Dual-Brain v3 Stateful Runtime Engine (`research/browser150m/v3_engine`)."""
from __future__ import annotations

from research.browser150m.v3_engine.calc_helper import (
    build_calc_scratchpad_notes,
    verify_equations_in_text,
)
from research.browser150m.v3_engine.card_normalizer import (
    normalize_ascii_text,
    normalize_page_card,
)
from research.browser150m.v3_engine.state_ledger import (
    STATE_LEDGER_SCHEMA_VERSION,
    ResumableStateLedger,
    ScratchpadEntry,
    StepRecord,
    UserPreferenceProfile,
    UserTurnRecord,
    canonical_action_sig,
    canonical_element_sig,
)
from research.browser150m.v3_engine.v3_policy import (
    DualBrainV3Policy,
    PluggableV3Brain,
    SlowPrefixKVCache,
    V3RuntimeConfig,
    deduplicate_card_facts,
)

__all__ = [
    "STATE_LEDGER_SCHEMA_VERSION",
    "ResumableStateLedger",
    "ScratchpadEntry",
    "StepRecord",
    "UserPreferenceProfile",
    "UserTurnRecord",
    "canonical_action_sig",
    "canonical_element_sig",
    "normalize_ascii_text",
    "normalize_page_card",
    "build_calc_scratchpad_notes",
    "verify_equations_in_text",
    "DualBrainV3Policy",
    "PluggableV3Brain",
    "SlowPrefixKVCache",
    "V3RuntimeConfig",
    "deduplicate_card_facts",
]
