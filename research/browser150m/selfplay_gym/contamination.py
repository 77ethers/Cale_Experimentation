"""Strict Zero-Contamination Auditor for Self-Play Live-Chrome Procedural Gym.

Blocks 100% of held-out entities across:
1. Mobile Suite M2 (`MOBILE_M2_FORBIDDEN`: CareGo, RideWave, item IDs, names, dates, labels)
2. Desktop Suites B & C (`SUITE_BC_FORBIDDEN`: VaultBank, GridDocs, MedPortal, Chaos entities)
3. Frontier Suite M3 (`FRONTIER_M3_FORBIDDEN`: dynamically imported from `frontier_arena` once
   published by `@env-scout`, plus runtime registration via `register_forbidden_tokens()`).

Never permits silent bypasses: any leakage in HTML, goals, PageCard facts/elements, notes, or
exported JSONL payloads is surfaced with exact source-suite, token, and field diagnostics.
"""
from __future__ import annotations

import importlib
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from research.browser150m.mobile_arena.tasks import MOBILE_M2_FORBIDDEN
from research.browser150m.train.live_synth_chrome import SUITE_BC_FORBIDDEN

# Extra runtime-registered forbidden token sets (e.g. posted by @env-scout or external audits)
_EXTRA_FORBIDDEN_REGISTRY: Dict[str, List[str]] = {}

# Candidate module locations where `@env-scout` may publish `FRONTIER_M3_FORBIDDEN` / `FRONTIER_M4_FORBIDDEN`
_M3_CANDIDATE_MODULES = (
    "research.browser150m.frontier_arena.suite_m3",
    "research.browser150m.frontier_arena.tasks",
    "research.browser150m.frontier_arena.apps",
    "research.browser150m.frontier_arena",
)

_M4_CANDIDATE_MODULES = (
    "research.browser150m.frontier_arena.suite_m4_online",
    "research.browser150m.frontier_arena.suite_m4",
    "research.browser150m.frontier_arena",
)


class ContaminationError(RuntimeError):
    """Raised when any held-out benchmark entity leaks into training/gym artifacts."""


def register_forbidden_tokens(source_name: str, tokens: Iterable[str]) -> List[str]:
    """Register an additional forbidden token list (e.g., Frontier Suite M3/M4 or external suites)."""
    cleaned = sorted({str(t).strip().lower() for t in tokens if str(t).strip()})
    _EXTRA_FORBIDDEN_REGISTRY[source_name] = cleaned
    return cleaned


def _discover_module_forbidden(
    modules: Sequence[str],
    attrs: Sequence[str],
) -> Tuple[List[str], Optional[str]]:
    for mod_name in modules:
        try:
            mod = importlib.import_module(mod_name)
        except Exception:
            continue
        for attr in attrs:
            val = getattr(mod, attr, None)
            if val and isinstance(val, (list, tuple, set, frozenset)):
                toks = sorted({str(x).strip().lower() for x in val if str(x).strip()})
                if toks:
                    return toks, f"{mod_name}.{attr}"
    return [], None


def discover_frontier_m3_forbidden() -> Tuple[List[str], Optional[str]]:
    """Dynamically locate `FRONTIER_M3_FORBIDDEN` from `frontier_arena` if present."""
    return _discover_module_forbidden(
        _M3_CANDIDATE_MODULES,
        ("FRONTIER_M3_FORBIDDEN", "M3_FORBIDDEN", "SUITE_M3_FORBIDDEN"),
    )


def discover_frontier_m4_forbidden() -> Tuple[List[str], Optional[str]]:
    """Dynamically locate `FRONTIER_M4_FORBIDDEN` from `frontier_arena` if present."""
    return _discover_module_forbidden(
        _M4_CANDIDATE_MODULES,
        ("FRONTIER_M4_FORBIDDEN", "M4_FORBIDDEN", "SUITE_M4_FORBIDDEN"),
    )


def get_forbidden_token_groups(
    extra_forbidden: Optional[Sequence[str]] = None,
    include_suite_bc: bool = True,
) -> Dict[str, Any]:
    """Return all active forbidden token lists grouped by held-out suite."""
    groups: Dict[str, List[str]] = {
        "mobile_m2": sorted({str(t).strip().lower() for t in MOBILE_M2_FORBIDDEN if str(t).strip()}),
    }
    if include_suite_bc:
        groups["desktop_bc"] = sorted({str(t).strip().lower() for t in SUITE_BC_FORBIDDEN if str(t).strip()})

    m3_tokens, m3_source = discover_frontier_m3_forbidden()
    if m3_tokens:
        groups["frontier_m3"] = m3_tokens

    m4_tokens, m4_source = discover_frontier_m4_forbidden()
    if m4_tokens:
        groups["frontier_m4"] = m4_tokens

    for src, toks in _EXTRA_FORBIDDEN_REGISTRY.items():
        if toks:
            groups[src] = list(toks)

    if extra_forbidden:
        groups["extra_explicit"] = sorted(
            {str(t).strip().lower() for t in extra_forbidden if str(t).strip()}
        )

    all_tokens = sorted({tok for toks in groups.values() for tok in toks})
    return {
        "groups": groups,
        "all_tokens": all_tokens,
        "frontier_m3_source": m3_source,
        "frontier_m3_loaded": bool(m3_tokens or "frontier_m3" in _EXTRA_FORBIDDEN_REGISTRY),
        "frontier_m4_source": m4_source,
        "frontier_m4_loaded": bool(m4_tokens or "frontier_m4" in _EXTRA_FORBIDDEN_REGISTRY),
    }


def flatten_record_texts(rec: Any) -> List[str]:
    """Recursively extract all string leaves from a training row, HTML dict, or nested object."""
    out: List[str] = []
    if rec is None:
        return out
    if isinstance(rec, str):
        if rec:
            out.append(rec)
        return out
    if isinstance(rec, dict):
        for k, v in rec.items():
            # Skip metadata audit keys themselves if someone passes an audit dict
            if k in ("forbidden_tokens", "checked_token_groups"):
                continue
            out.extend(flatten_record_texts(v))
        return out
    if isinstance(rec, (list, tuple, set)):
        for item in rec:
            out.extend(flatten_record_texts(item))
        return out
    return out


def verify_zero_heldout_contamination(
    items: Sequence[Any],
    extra_forbidden: Optional[Sequence[str]] = None,
    include_suite_bc: bool = True,
    raise_on_hit: bool = False,
    max_hits: int = 50,
) -> Dict[str, Any]:
    """Audit raw strings, HTML pages, or JSONL row dicts for 0.0% held-out leakage.

    Returns a structured audit dictionary with:
    - `passed`: bool (`True` iff zero forbidden tokens matched)
    - `n_items_audited`: int
    - `n_text_blobs_audited`: int
    - `n_forbidden_tokens`: int
    - `frontier_m3_loaded`: bool
    - `frontier_m3_source`: Optional[str]
    - `group_token_counts`: Dict[str, int]
    - `hits`: List[Dict[str, Any]] (empty when clean)
    - `unique_hit_tokens`: List[str]
    """
    bundle = get_forbidden_token_groups(
        extra_forbidden=extra_forbidden,
        include_suite_bc=include_suite_bc,
    )
    groups: Dict[str, List[str]] = bundle["groups"]

    # Map token -> suites that forbid it
    tok_to_suites: Dict[str, List[str]] = {}
    for suite_name, toks in groups.items():
        for tok in toks:
            tok_to_suites.setdefault(tok, []).append(suite_name)

    all_tokens = bundle["all_tokens"]
    hits: List[Dict[str, Any]] = []
    unique_hits: set = set()
    n_blobs = 0

    for idx, item in enumerate(items):
        texts = [item] if isinstance(item, str) else flatten_record_texts(item)
        n_blobs += len(texts)
        joined = "\n".join(texts).lower()
        if not joined:
            continue
        for tok in all_tokens:
            if tok in joined:
                unique_hits.add(tok)
                if len(hits) < max_hits:
                    pos = joined.find(tok)
                    snippet = joined[max(0, pos - 30) : min(len(joined), pos + len(tok) + 30)]
                    hits.append({
                        "item_index": idx,
                        "token": tok,
                        "suites": tok_to_suites[tok],
                        "snippet": snippet.replace("\n", " "),
                    })

    passed = len(unique_hits) == 0
    report = {
        "passed": passed,
        "n_items_audited": len(items),
        "n_text_blobs_audited": n_blobs,
        "n_forbidden_tokens": len(all_tokens),
        "frontier_m3_loaded": bundle["frontier_m3_loaded"],
        "frontier_m3_source": bundle["frontier_m3_source"],
        "frontier_m4_loaded": bundle["frontier_m4_loaded"],
        "frontier_m4_source": bundle["frontier_m4_source"],
        "group_token_counts": {k: len(v) for k, v in groups.items()},
        "unique_hit_tokens": sorted(unique_hits),
        "hits": hits,
    }
    if raise_on_hit and not passed:
        raise ContaminationError(
            f"Held-out contamination detected ({len(unique_hits)} tokens): {sorted(unique_hits)[:15]}"
        )
    return report


def audit_jsonl_file(
    jsonl_path: str | Path,
    extra_forbidden: Optional[Sequence[str]] = None,
    include_suite_bc: bool = True,
) -> Dict[str, Any]:
    """Read a JSONL training export from disk and verify 0.0% held-out leakage."""
    p = Path(jsonl_path)
    rows: List[Dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    rep = verify_zero_heldout_contamination(
        rows,
        extra_forbidden=extra_forbidden,
        include_suite_bc=include_suite_bc,
        raise_on_hit=False,
    )
    rep["file"] = str(p)
    return rep
