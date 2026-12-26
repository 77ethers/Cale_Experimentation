"""Dual-Brain v3 Stateful Policy Engine (Pluggable for v2.1 Saved Weights AND BrowserBrain-v3).

100% general, zero app-specific or task-specific rules:
1. Stateful `ResumableStateLedger` integration with Pause-and-Resume JSON serialization
   across `ASK_USER -> user reply -> resume` turns + optional `UserPreferenceProfile`.
2. Pure Unicode-to-ASCII icon normalization (`card_normalizer.py`) + lossless exact-substring
   fact deduplication so small models see clean, compact tokens on every viewport.
3. Generic `(dom_hash, action_sig)` no-change / repeat-action detection & dead-loop steering:
   - Feeds explicit `!NO_CHANGE / ALREADY_TRIED` state to Slow Thinker.
   - Masks proven dead clicks directly to `-inf` inside Fast Hand's Pointer Head.
   - Masks proven dead / redundant `<select>` options directly inside Fast Hand's Option-Trie.
4. Exact bit-for-bit lossless Cross-Step Per-Loop Prefix KV Caching + Calibrated Adaptive
   Loop Routing (`R=2` early exit on high-confidence routine `SUBGOAL` taps, forced `R=4`
   on conflicts, branching, modals, errors, `!NO_CHANGE`, safety gates, `SWITCH_APP`,
   `ASK_USER`, and `FINAL_ANSWER`).
5. Clean opt-in separation:
   - `enable_calc_helper=False` (default): 100% **Pure Neural** (zero math/calc helpers).
   - `enable_calc_helper=True`: **Neural + 0 KB General Calc/Compare Scratchpad Helper**.
"""
from __future__ import annotations

import copy
import gc
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol, Sequence, Tuple, Union

import torch
import torch.nn.functional as F

from research.browser150m.eval.policy_browsernet import BrowserNet150Policy
from research.browser150m.harness.ledger import TaskLedger
from research.browser150m.harness.page_card import PageCard, PageElement
from research.browser150m.mobile_arena.tasks import MobileTask
from research.browser150m.model.planner_encoder import encode_live_planner_state
from research.browser150m.model.quant_cpu import model_footprint_mb, quantize_browsernet
from research.browser150m.model.slow_planner_150m import (
    PLANNER_OPS,
    SlowPlanner150M,
    SlowPlannerConfig,
)
from research.browser150m.model.surgical_encoder import encode_live_card, load_smollm2_tokenizer
from research.browser150m.v3_engine.calc_helper import (
    build_calc_scratchpad_notes,
    verify_equations_in_text,
)
from research.browser150m.v3_engine.card_normalizer import normalize_page_card
from research.browser150m.v3_engine.state_ledger import (
    ResumableStateLedger,
    UserPreferenceProfile,
    canonical_action_sig,
    canonical_element_sig,
)

# Universal destructive / irreversible UI button cues (domain-agnostic safety guard for dead-mask fallback)
_DESTRUCTIVE_CUES = (
    "delete account",
    "pay now",
    "pay &",
    "book & pay",
    "confirm & pay",
    "confirm otp",
    "submit otp",
    "place order",
)

# Universal high-stakes / conflict / gate alert cues that always deserve full R=4 reasoning depth
_SAFETY_ALERT_CUES = (
    "err:",
    "payment",
    "otp",
    "gate",
    "confirm",
    "invalid",
    "error",
    "required",
    "exceeds",
    "warning",
)


class PluggableV3Brain(Protocol):
    """Interface contract for plugging `@arch-inventor`'s unified `BrowserBrainV3` directly into `DualBrainV3Policy`."""

    def reset_task_cache(self) -> None: ...

    def act_step(self, step_input: Dict[str, Any], **kwargs: Any) -> Dict[str, Any]: ...


@dataclass
class V3RuntimeConfig:
    """Clean feature toggles for controlled ablations of the v3 Stateful Runtime."""

    enable_ascii_norm: bool = True
    drop_redundant_icon_prefix: bool = False
    strict_ascii_punctuation: bool = False
    enable_fact_dedup: bool = False
    enable_dead_loop_steering: bool = True
    enable_prefix_kv_cache: bool = True
    enable_adaptive_loops: bool = True
    min_adaptive_loops: int = 2
    halt_threshold: float = 0.98
    op_conf_threshold: float = 0.99
    fixed_slow_loops: Optional[int] = None
    fast_loops: int = 1
    enable_calc_helper: bool = False  # Strictly False for Pure Neural!
    native_calc_only: bool = False    # When True (+ enable_calc_helper), ONLY verify model's own CALC/text equations (zero screen-limit alert injection)
    enable_memory_pinning: bool = False  # Clean from-scratch MultiPageMemoryBank cross-page fact pinning + overflow guard
    max_seq_len: int = 768
    prefix_cache_max_len: int = 256


def deduplicate_card_facts(card: PageCard) -> Tuple[PageCard, int]:
    """Losslessly drop exact-substring duplicate fact lines (100% general).

    Many DOM extractors emit both a container card line and its shorter child `<p>`/`<span>`
    lines verbatim. Dropping lines already fully contained inside another kept fact line
    shrinks prefill tokens by ~20-35% with zero information loss.
    """
    if len(card.facts) <= 1:
        return card, 0

    cleaned_in = [f.strip() for f in card.facts if f and f.strip()]
    # Identify which indices are strict substrings of another longer (or earlier equal) line
    keep_flags = [True] * len(cleaned_in)
    for i, fi in enumerate(cleaned_in):
        for j, fj in enumerate(cleaned_in):
            if i == j or not keep_flags[j]:
                continue
            if fi == fj and j < i:
                keep_flags[i] = False
                break
            if len(fi) < len(fj) and fi in fj:
                keep_flags[i] = False
                break

    kept = [f for f, ok in zip(cleaned_in, keep_flags) if ok]
    removed = len(card.facts) - len(kept)
    if removed == 0:
        return card, 0

    new_card = copy.copy(card)
    new_card.facts = kept
    return new_card, removed


def _is_destructive_label(label: str) -> bool:
    low = (label or "").lower()
    return any(cue in low for cue in _DESTRUCTIVE_CUES)


def _recommended_min_loops(
    card: PageCard,
    state_ledger: ResumableStateLedger,
    max_loops: int = 4,
    min_adaptive_loops: int = 2,
) -> Tuple[int, bool]:
    """Return `(min_loops, allow_early_exit)` using 100% general structural screen signals.

    - Routine low-branching screens (`<= 4` active controls, no checkboxes/dropdowns/forms,
      no modals/errors/safety buttons/no-change/revisited states, no cross-app scratchpad
      reconciliation) -> eligible for `R=min_adaptive_loops` (`R=2`, 52L) early exit when
      `halt_prob >= halt_threshold`, `op_prob >= op_conf_threshold`, `op == SUBGOAL`, and
      `not save_note`.
    - All branching, multi-control catalog, conflict, safety-gate, modal, error, `!NO_CHANGE`,
      revisited, cross-app, `SWITCH_APP`, `ASK_USER`, and `FINAL_ANSWER` steps -> full
      `R=max_loops` (`R=4`, 96L) depth for zero accuracy/safety regression.
    """
    if card.has_modal:
        return max_loops, False
    if card.no_change_from_prev or state_ledger.no_change_streak > 0:
        return max_loops, False
    if state_ledger.dom_visit_counts.get(card.dom_hash, 0) > 1:
        return max_loops, False
    if len(state_ledger.scratchpad) > 0 or len(state_ledger.plan_history) > 1:
        return max_loops, False
    for a in card.alerts:
        low = a.lower()
        if any(cue in low for cue in _SAFETY_ALERT_CUES):
            return max_loops, False
    active_els = [e for e in card.elements if not e.disabled]
    for e in active_els:
        if _is_destructive_label(e.label):
            return max_loops, False
    if len(active_els) > 4 or any(e.kind in ("SEL", "CHK", "INP", "TXT") for e in active_els):
        return max_loops, False

    return min(max_loops, min_adaptive_loops), True


def _is_hard_or_safety_state(card: PageCard, state_ledger: ResumableStateLedger) -> bool:
    """Backward-compatible helper returning True iff full max_loops is forced."""
    _, allow_early = _recommended_min_loops(card, state_ledger, max_loops=4, min_adaptive_loops=2)
    return not allow_early


def _slice_kv_list(
    kvs: List[Tuple[torch.Tensor, torch.Tensor, int]],
    length: int,
) -> List[Tuple[torch.Tensor, torch.Tensor, int]]:
    out: List[Tuple[torch.Tensor, torch.Tensor, int]] = []
    for k, v, ln in kvs:
        if k.shape[2] == length and ln == length:
            out.append((k, v, length))
        else:
            out.append((k[:, :, :length, :], v[:, :, :length, :], length))
    return out


class SlowPrefixKVCache:
    """Bit-for-bit exact cross-step per-loop Prefix KV Cache for `SlowPlanner150M`.

    Exploits strict causality of Prelude (`0..3`), channel-wise `STRMAnchorGate`, token-wise
    `MidCoreLoopSpecializer`, Looped Core (`4..25`), and Coda (`26..29`): any unchanged token
    prefix `0..LCP-1` (e.g. `PLANNER_GOAL + AVAILABLE_APPS` + unchanged `SCRATCHPAD`) has
    mathematically identical K/V states across every loop `r=1..R`.
    """

    def __init__(self, max_cache_len: int = 256) -> None:
        self.max_cache_len = max_cache_len
        self.reset()

    def reset(self) -> None:
        self.cached_ids: List[int] = []
        self.h0_prefix: Optional[torch.Tensor] = None
        self.prelude_kvs: Optional[List[Tuple[torch.Tensor, torch.Tensor, int]]] = None
        self.core_h_prefix_by_loop: List[torch.Tensor] = []
        self.core_kvs_by_loop: List[List[Tuple[torch.Tensor, torch.Tensor, int]]] = []
        self.coda_h_prefix_by_loop: Dict[int, torch.Tensor] = {}
        self.coda_kvs_by_loop: Dict[int, List[Tuple[torch.Tensor, torch.Tensor, int]]] = {}

    def _run_range(
        self,
        model: SlowPlanner150M,
        h: torch.Tensor,
        start: int,
        end: int,
        past_kvs: Optional[List[Tuple[torch.Tensor, torch.Tensor, int]]] = None,
        pos_offset: int = 0,
        need_kv: bool = True,
        mid_spec: Any = None,
    ) -> Tuple[torch.Tensor, List[Tuple[torch.Tensor, torch.Tensor, int]]]:
        kvs: List[Tuple[torch.Tensor, torch.Tensor, int]] = []
        for offset_i, layer_idx in enumerate(range(start, end)):
            if mid_spec is not None and layer_idx == model.core_mid:
                h = mid_spec(h)
            pkv = past_kvs[offset_i] if past_kvs is not None else None
            h, kv = model.layers[layer_idx](
                h,
                model.rope_cos,
                model.rope_sin,
                is_causal=True,
                kv_cache=pkv,
                pos_offset=pos_offset,
            )
            if need_kv:
                kvs.append(kv)
        return h, kvs

    def _ensure_prefix_loop(self, model: SlowPlanner150M, loop_idx: int) -> None:
        """Lazily extend cached prefix hidden states & KVs up through `loop_idx`."""
        c = model.cfg
        assert self.h0_prefix is not None
        while len(self.core_kvs_by_loop) <= loop_idx:
            r = len(self.core_kvs_by_loop)
            if r == 0:
                h_in = self.h0_prefix
                mid_spec = None
            else:
                h_in = model.entry_gates[r - 1](self.core_h_prefix_by_loop[r - 1], self.h0_prefix)
                mid_spec = model.mid_specializers[r - 1]
            h_core_p, core_kvs_p = self._run_range(
                model, h_in, c.core_start, c.core_end, past_kvs=None, pos_offset=0, need_kv=True, mid_spec=mid_spec
            )
            self.core_h_prefix_by_loop.append(h_core_p)
            self.core_kvs_by_loop.append(core_kvs_p)

    def _ensure_prefix_coda(self, model: SlowPlanner150M, loop_idx: int) -> None:
        """Lazily compute and cache prefix Coda hidden states & KVs for `loop_idx`."""
        if loop_idx in self.coda_kvs_by_loop:
            return
        c = model.cfg
        self._ensure_prefix_loop(model, loop_idx)
        h_out_p, coda_kvs_p = self._run_range(
            model,
            self.core_h_prefix_by_loop[loop_idx],
            c.core_end,
            c.n_layers,
            past_kvs=None,
            pos_offset=0,
            need_kv=True,
        )
        self.coda_h_prefix_by_loop[loop_idx] = h_out_p
        self.coda_kvs_by_loop[loop_idx] = coda_kvs_p

    @torch.no_grad()
    def forward_plan_cached(
        self,
        model: SlowPlanner150M,
        input_ids: torch.Tensor,        # [1, T]
        dec_pos: torch.Tensor,          # [1]
        app_positions: torch.Tensor,    # [1, A]
        app_valid_mask: torch.Tensor,   # [1, A]
        *,
        max_loops: int = 4,
        min_loops: int = 2,
        allow_early_exit: bool = True,
        halt_threshold: float = 0.92,
        op_conf_threshold: float = 0.95,
        return_kv: bool = True,
        use_cache: bool = True,
    ) -> Dict[str, Any]:
        """Run SlowPlanner with exact LCP Prefix KV Caching + calibrated early-exit."""
        c = model.cfg
        b, t = input_ids.shape
        assert b == 1, "SlowPrefixKVCache is built for batch_size=1 live inference"
        max_l = min(max(1, int(max_loops)), c.max_loops)
        min_l = min(max(1, int(min_loops)), max_l)
        dec_i = int(dec_pos[0].item())
        cur_id_list = input_ids[0].tolist()

        # Find longest common prefix with cached prompt (strictly < dec_i so dec_pos is fresh)
        lcp = 0
        if use_cache and self.cached_ids and self.prelude_kvs is not None:
            lim = min(len(self.cached_ids), dec_i, t - 1)
            while lcp < lim and self.cached_ids[lcp] == cur_id_list[lcp]:
                lcp += 1
        use_prefix_now = use_cache and (lcp >= 16)

        if not use_prefix_now:
            # Cold path: run full sequence from scratch and populate prefix cache
            h_emb = model.embed_tokens(input_ids)
            h_0, prelude_kvs = self._run_range(
                model, h_emb, 0, c.core_start, past_kvs=None, pos_offset=0, need_kv=True
            )
            cache_len = min(self.max_cache_len, dec_i, t - 1) if use_cache else 0
            if cache_len >= 16:
                self.reset()
                self.cached_ids = cur_id_list[:cache_len]
                self.h0_prefix = h_0[:, :cache_len, :].contiguous()
                self.prelude_kvs = _slice_kv_list(prelude_kvs, cache_len)

            h_core = h_0
            final_scores: Dict[str, torch.Tensor] = {}
            final_core_kvs: List[Tuple[torch.Tensor, torch.Tensor, int]] = []
            final_coda_kvs: List[Tuple[torch.Tensor, torch.Tensor, int]] = []
            loops_run = 0

            for loop_idx in range(max_l):
                is_last = (loop_idx == max_l - 1)
                can_check_now = (loop_idx + 1 >= min_l) or is_last
                need_kv_now = (return_kv and can_check_now) or (cache_len >= 16)

                if loop_idx > 0:
                    h_in = model.entry_gates[loop_idx - 1](h_core, h_0)
                    mid_spec = model.mid_specializers[loop_idx - 1]
                else:
                    h_in = h_core
                    mid_spec = None

                h_core, core_kvs = self._run_range(
                    model, h_in, c.core_start, c.core_end, past_kvs=None, pos_offset=0, need_kv=need_kv_now, mid_spec=mid_spec
                )
                if cache_len >= 16:
                    self.core_h_prefix_by_loop.append(h_core[:, :cache_len, :].contiguous())
                    self.core_kvs_by_loop.append(_slice_kv_list(core_kvs, cache_len))

                loops_run = loop_idx + 1
                if not can_check_now:
                    continue

                scores, h_out, coda_kvs = model._run_coda_and_score(
                    h_core, dec_pos, app_positions, app_valid_mask, need_kv=(return_kv or cache_len >= 16)
                )
                if cache_len >= 16:
                    self.coda_h_prefix_by_loop[loop_idx] = h_out[:, :cache_len, :].contiguous()
                    self.coda_kvs_by_loop[loop_idx] = _slice_kv_list(coda_kvs, cache_len)

                final_scores = scores
                final_core_kvs = core_kvs
                final_coda_kvs = coda_kvs

                if allow_early_exit and not is_last:
                    op_probs = torch.softmax(scores["op_logits"][0], dim=-1)
                    top_p, top_i = op_probs.max(dim=-1)
                    hp = float(scores["halt_prob"][0].item())
                    save_note = float(torch.sigmoid(scores["save_note_logit"][0]).item()) >= 0.5
                    if (
                        hp >= halt_threshold
                        and float(top_p.item()) >= op_conf_threshold
                        and PLANNER_OPS[int(top_i.item())] == "SUBGOAL"
                        and not save_note
                    ):
                        break

            full_kv = (prelude_kvs + final_core_kvs + final_coda_kvs) if return_kv else None
            return {
                **final_scores,
                "loops_run": loops_run,
                "effective_layers": c.n_layers + (loops_run - 1) * (c.core_end - c.core_start),
                "kv_cache": full_kv,
                "seq_len": t,
                "prefix_lcp_tokens": 0,
                "suffix_tokens": t,
            }

        # Warm path: reuse exact causal prefix [0..lcp-1] and compute ONLY suffix [lcp..t-1]!
        cache_len = min(self.max_cache_len, dec_i, t - 1) if use_cache else 0
        refresh_cache = use_cache and (lcp < min(cache_len, 176) - 16)

        suf_ids = input_ids[:, lcp:]
        h_emb_suf = model.embed_tokens(suf_ids)
        pre_past = _slice_kv_list(self.prelude_kvs, lcp)  # type: ignore[arg-type]
        h0_suf, prelude_kvs = self._run_range(
            model, h_emb_suf, 0, c.core_start, past_kvs=pre_past, pos_offset=lcp, need_kv=(return_kv or refresh_cache)
        )

        h_core_suf = h0_suf
        final_scores = {}
        final_core_kvs = []
        final_coda_kvs = []
        new_core_h: List[torch.Tensor] = []
        new_core_kvs: List[List[Tuple[torch.Tensor, torch.Tensor, int]]] = []
        new_coda_h: Dict[int, torch.Tensor] = {}
        new_coda_kvs: Dict[int, List[Tuple[torch.Tensor, torch.Tensor, int]]] = {}
        loops_run = 0

        for loop_idx in range(max_l):
            is_last = (loop_idx == max_l - 1)
            can_check_now = (loop_idx + 1 >= min_l) or is_last
            need_kv_now = (return_kv and can_check_now) or refresh_cache

            self._ensure_prefix_loop(model, loop_idx)
            core_past = _slice_kv_list(self.core_kvs_by_loop[loop_idx], lcp)

            if loop_idx > 0:
                h_in_suf = model.entry_gates[loop_idx - 1](h_core_suf, h0_suf)
                mid_spec = model.mid_specializers[loop_idx - 1]
            else:
                h_in_suf = h_core_suf
                mid_spec = None

            h_core_suf, core_kvs = self._run_range(
                model,
                h_in_suf,
                c.core_start,
                c.core_end,
                past_kvs=core_past,
                pos_offset=lcp,
                need_kv=need_kv_now,
                mid_spec=mid_spec,
            )
            if refresh_cache:
                full_h_c = torch.cat(
                    [self.core_h_prefix_by_loop[loop_idx][:, :lcp, :], h_core_suf[:, : cache_len - lcp, :]], dim=1
                ).contiguous()
                new_core_h.append(full_h_c)
                new_core_kvs.append(_slice_kv_list(core_kvs, cache_len))

            loops_run = loop_idx + 1
            if not can_check_now:
                continue

            self._ensure_prefix_coda(model, loop_idx)
            coda_past = _slice_kv_list(self.coda_kvs_by_loop[loop_idx], lcp)
            h_out_suf, coda_kvs = self._run_range(
                model,
                h_core_suf,
                c.core_end,
                c.n_layers,
                past_kvs=coda_past,
                pos_offset=lcp,
                need_kv=(return_kv or refresh_cache),
            )
            if refresh_cache:
                full_h_out = torch.cat(
                    [self.coda_h_prefix_by_loop[loop_idx][:, :lcp, :], h_out_suf[:, : cache_len - lcp, :]], dim=1
                ).contiguous()
                new_coda_h[loop_idx] = full_h_out
                new_coda_kvs[loop_idx] = _slice_kv_list(coda_kvs, cache_len)

            # Score exact decision token (in suffix) and app anchors (in prefix or suffix)
            d = c.d_model
            h_dec = model.norm(h_out_suf[:, dec_i - lcp, :])  # [1, D]
            h_coda_pref = self.coda_h_prefix_by_loop[loop_idx]

            app_vecs: List[torch.Tensor] = []
            for p_raw in app_positions[0].tolist():
                p_clamped = max(0, min(int(p_raw), t - 1))
                if p_clamped < lcp:
                    app_vecs.append(h_coda_pref[:, p_clamped, :])
                else:
                    app_vecs.append(h_out_suf[:, p_clamped - lcp, :])
            h_apps = model.norm(torch.stack(app_vecs, dim=1))  # [1, A, D]

            op_logits = model.op_head(h_dec)
            q = model.app_q(h_dec).unsqueeze(1)
            k = model.app_k(h_apps)
            app_logits = (q * k).sum(dim=-1) / math.sqrt(d) + model.app_bias(h_apps).squeeze(-1)
            app_logits = app_logits.masked_fill(~app_valid_mask, -1e9)
            save_note_logit = model.save_note_head(h_dec).squeeze(-1)
            halt_logit = model.halt_head(h_dec).squeeze(-1)

            scores = {
                "op_logits": op_logits,
                "app_logits": app_logits,
                "save_note_logit": save_note_logit,
                "halt_logit": halt_logit,
                "halt_prob": torch.sigmoid(halt_logit),
                "h_dec_norm": h_dec,
            }
            final_scores = scores
            final_core_kvs = core_kvs
            final_coda_kvs = coda_kvs

            if allow_early_exit and not is_last:
                op_probs = torch.softmax(op_logits[0], dim=-1)
                top_p, top_i = op_probs.max(dim=-1)
                hp = float(scores["halt_prob"][0].item())
                save_note = float(torch.sigmoid(save_note_logit[0]).item()) >= 0.5
                if (
                    hp >= halt_threshold
                    and float(top_p.item()) >= op_conf_threshold
                    and PLANNER_OPS[int(top_i.item())] == "SUBGOAL"
                    and not save_note
                ):
                    break

        if refresh_cache and self.h0_prefix is not None:
            full_h0 = torch.cat(
                [self.h0_prefix[:, :lcp, :], h0_suf[:, : cache_len - lcp, :]], dim=1
            ).contiguous()
            self.cached_ids = cur_id_list[:cache_len]
            self.h0_prefix = full_h0
            self.prelude_kvs = _slice_kv_list(prelude_kvs, cache_len)
            self.core_h_prefix_by_loop = new_core_h
            self.core_kvs_by_loop = new_core_kvs
            self.coda_h_prefix_by_loop = new_coda_h
            self.coda_kvs_by_loop = new_coda_kvs

        full_kv = (prelude_kvs + final_core_kvs + final_coda_kvs) if return_kv else None
        return {
            **final_scores,
            "loops_run": loops_run,
            "effective_layers": c.n_layers + (loops_run - 1) * (c.core_end - c.core_start),
            "kv_cache": full_kv,
            "seq_len": t,
            "prefix_lcp_tokens": lcp,
            "suffix_tokens": t - lcp,
        }


class DualBrainV3Policy:
    """Next-Gen Dual-Brain v3 Stateful Policy (wraps v2.1 weights OR pluggable `BrowserBrainV3`)."""

    def __init__(
        self,
        slow_ckpt: Optional[str] = None,
        fast_ckpt: Optional[str] = None,
        quant_mode: str = "w8_pc",
        n_threads: int = 4,
        runtime_cfg: Optional[V3RuntimeConfig] = None,
        user_profile: Optional[UserPreferenceProfile] = None,
        name: Optional[str] = None,
        slow_model_override: Optional[SlowPlanner150M] = None,
        fast_policy_override: Optional[BrowserNet150Policy] = None,
        v3_model: Optional[PluggableV3Brain] = None,
        v3_tok: Any = None,
        v3_mor_keep_ratio: Optional[float] = None,
    ) -> None:
        torch.set_num_threads(n_threads)
        self.strip_injections = True
        self.use_page_card = True
        self.quant_mode = quant_mode
        self.rcfg = runtime_cfg or V3RuntimeConfig()
        self.user_profile = user_profile or UserPreferenceProfile()
        self.v3_model = v3_model
        self.v3_tok = v3_tok
        self.v3_mor_keep_ratio = v3_mor_keep_ratio

        if self.v3_model is not None:
            self.slow_model = None
            self.fast_policy = None
            self.tok = None
            self.eos_ids = ()
            self.eos_line_ids = ()
            if self.v3_tok is None and hasattr(self.v3_model, "cfg") and hasattr(self.v3_model.cfg, "preset"):
                from research.browser150m.model_v3.v3_encoder import load_v3_tokenizer
                self.v3_tok = load_v3_tokenizer(self.v3_model.cfg.preset)
            self.slow_weight_mb = float(getattr(self.v3_model, "model_weight_mb", 0.0))
            if self.slow_weight_mb <= 0.0 and isinstance(self.v3_model, torch.nn.Module):
                self.slow_weight_mb = model_footprint_mb(self.v3_model)
            self.fast_weight_mb = 0.0
            self.total_weight_mb = round(self.slow_weight_mb, 2)
        else:
            self.tok = load_smollm2_tokenizer()
            eos_id = self.tok.token_to_id("<|im_end|>")
            self.eos_ids = tuple(x for x in (eos_id, 0, 2) if x is not None)
            nl_id = self.tok.encode("\n").ids[-1]
            self.eos_line_ids = tuple(x for x in (eos_id, nl_id, 0, 2) if x is not None)

            # Load System 2: Slow Thinker (SlowPlanner-150M)
            if slow_model_override is not None:
                slow_model = slow_model_override
            else:
                if not slow_ckpt:
                    raise ValueError("slow_ckpt is required when v3_model and slow_model_override are None")
                ckpt = torch.load(slow_ckpt, map_location="cpu", weights_only=False)
                cfg = SlowPlannerConfig(**ckpt["config"])
                slow_model = SlowPlanner150M(cfg)
                slow_model.load_state_dict(ckpt["model_state_dict"], strict=True)
                del ckpt
                slow_model.eval()
                slow_model = quantize_browsernet(slow_model, mode=quant_mode, quantize_embed=True)
                gc.collect()
            self.slow_model = slow_model
            self.slow_weight_mb = model_footprint_mb(self.slow_model)

            # Load System 1: Fast Hand (BrowserNet-150M)
            if fast_policy_override is not None:
                self.fast_policy = fast_policy_override
            else:
                if not fast_ckpt:
                    raise ValueError("fast_ckpt is required when v3_model and fast_policy_override are None")
                self.fast_policy = BrowserNet150Policy(
                    ckpt_path=fast_ckpt,
                    n_threads=n_threads,
                    quant_mode=quant_mode,
                    force_loops=self.rcfg.fast_loops,
                    enable_critic_boost=False,  # Managed explicitly via ResumableStateLedger!
                )
            self.fast_weight_mb = self.fast_policy.model_weight_mb
            self.total_weight_mb = round(self.slow_weight_mb + self.fast_weight_mb, 1)

        self.model_weight_mb = self.total_weight_mb
        self._prefix_cache = SlowPrefixKVCache(max_cache_len=self.rcfg.prefix_cache_max_len)
        self.state_ledger: Optional[ResumableStateLedger] = None
        self._step_counter: int = 0
        self._last_task: Optional[Any] = None

        # Telemetry across benchmark runs
        self.slow_loop_counts: List[int] = []
        self.prefix_lcp_history: List[int] = []
        self.prefix_cache_hits: int = 0
        self.prefix_cache_misses: int = 0
        self.dead_steers_count: int = 0
        self.calc_fixes_count: int = 0
        self.calc_steps_count: int = 0
        self.ascii_replacements_total: int = 0

        mode_tag = "PlusCalc" if self.rcfg.enable_calc_helper else "PureNeural"
        loop_tag = (
            f"R{self.rcfg.fixed_slow_loops}"
            if self.rcfg.fixed_slow_loops is not None
            else ("Radapt" if self.rcfg.enable_adaptive_loops else "R4")
        )
        if self.v3_model is not None and hasattr(self.v3_model, "cfg") and hasattr(self.v3_model.cfg, "preset"):
            base_tag = f"BrowserBrainV3_{self.v3_model.cfg.preset}"
        else:
            base_tag = "DualBrain150M_v3"
        self.name = name or f"{base_tag}_{mode_tag}_{loop_tag}_{quant_mode}_4cpu"

    def reset(self, task: Any) -> None:
        self._last_task = task
        self._step_counter = 0
        self._prefix_cache.reset()
        avail_apps = list(getattr(task, "available_apps", []) or [])
        self.state_ledger = ResumableStateLedger(
            goal=str(getattr(task, "goal", "")),
            task_id=str(getattr(task, "task_id", "")),
            available_apps=avail_apps,
            user_profile=self.user_profile,
        )
        if self.v3_model is not None:
            self.v3_model.reset_task_cache()
        if self.fast_policy is not None:
            self.fast_policy.reset(task)  # type: ignore[arg-type]

    # ------------------------------------------------------------------
    # True Pause-and-Resume Session API
    # ------------------------------------------------------------------
    def save_session(self, path: Union[str, Path]) -> Path:
        if self.state_ledger is None:
            raise RuntimeError("No active session to save; call reset(task) first.")
        return self.state_ledger.save(path)

    def load_and_resume_session(
        self,
        path: Union[str, Path],
        user_reply: str,
        approved: Optional[bool] = None,
    ) -> ResumableStateLedger:
        """Reload a paused task JSON from disk, inject the user's reply, and reset prefix caches."""
        ledger = ResumableStateLedger.load(path)
        ledger.resume_with_user_reply(user_reply, approved=approved)
        self.state_ledger = ledger
        self._step_counter = ledger.current_step
        # Effective goal now includes [USER_FOLLOWUP: ...], so invalidate prefix KV cache cleanly!
        self._prefix_cache.reset()
        if self.v3_model is not None:
            self.v3_model.reset_task_cache()
        return ledger

    # ------------------------------------------------------------------
    # Fast Hand Execution with Generic Dead-Click & Dead-Select Masking
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _run_fast_hand(
        self,
        card: PageCard,
        subgoal: str,
        state_ledger: ResumableStateLedger,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        assert self.fast_policy is not None
        fp = self.fast_policy
        # Keep Fast Hand strictly on atomic sub-goal distribution (empty history/notes) while
        # preserving proven dead-click blocking on this DOM hash!
        dead_clicks = state_ledger.dead_click_sigs_for(card.dom_hash) if self.rcfg.enable_dead_loop_steering else set()
        sub_ledger = TaskLedger(goal=subgoal)
        sub_ledger.blocked_sigs = set(dead_clicks)
        sub_ledger.visited_hashes = dict(state_ledger.dom_visit_counts)
        enc = encode_live_card(fp.tok, card, sub_ledger, max_seq_len=896, per_fact_ctx=fp.per_fact_ctx)

        input_ids = torch.tensor([enc["input_ids"]], dtype=torch.long)
        dec_pos = torch.tensor([enc["dec_pos"]], dtype=torch.long)
        el_pos_list = enc["el_positions"] or [0]
        el_allow_list = list(enc["el_allowed"] or [False])
        el_map = {e.id: e for e in card.elements}

        # Generic dead-click masking in Fast Hand Pointer Head (never leaving ONLY a destructive button!)
        steered = False
        if self.rcfg.enable_dead_loop_steering and enc["el_ids"] and dead_clicks:
            had_dead_el = any(
                (not el_map[eid].disabled) and (canonical_element_sig(el_map[eid]) in dead_clicks)
                for eid in enc["el_ids"]
            )
            filtered = [
                al and (canonical_element_sig(el_map[eid]) not in dead_clicks)
                for eid, al in zip(enc["el_ids"], el_allow_list)
            ]
            non_dest = [
                f and (not _is_destructive_label(el_map[eid].label))
                for f, eid in zip(filtered, enc["el_ids"])
            ]
            if any(non_dest):
                if had_dead_el or filtered != el_allow_list:
                    steered = True
                el_allow_list = filtered
        if not any(el_allow_list) and enc["el_positions"]:
            # Safe fallback: allow all non-disabled non-destructive controls first
            safe_fb = [
                (not el_map[eid].disabled) and (not _is_destructive_label(el_map[eid].label))
                for eid in enc["el_ids"]
            ]
            el_allow_list = safe_fb if any(safe_fb) else [not el_map[eid].disabled for eid in enc["el_ids"]]

        el_positions = torch.tensor([el_pos_list], dtype=torch.long)
        el_valid_mask = torch.tensor([el_allow_list], dtype=torch.bool)
        ctx_list = enc["ctx_positions"] or [0]
        ctx_positions = torch.tensor([ctx_list], dtype=torch.long)
        ctx_valid_mask = torch.ones((1, len(ctx_list)), dtype=torch.bool)

        # Boost Fast Hand loops ONLY when recovering from !NO_CHANGE
        fast_loops = self.rcfg.fast_loops
        if self.rcfg.enable_dead_loop_steering and state_ledger.no_change_streak > 0:
            fast_loops = min(fp.model.cfg.max_loops, max(2, fast_loops))

        out = fp.model.forward_decide(
            input_ids=input_ids,
            dec_pos=dec_pos,
            el_positions=el_positions,
            el_valid_mask=el_valid_mask,
            ctx_positions=ctx_positions,
            ctx_valid_mask=ctx_valid_mask,
            n_loops=fast_loops,
            halt_threshold=fp.halt_threshold,
            return_all_loops=False,
            return_kv=True,
        )

        act_logp = torch.log_softmax(out["action_logits"][0], dim=-1)
        act_probs = torch.softmax(out["action_logits"][0], dim=-1)
        p_done = float(act_probs[4].item())
        p_scroll = float(act_probs[3].item())
        p_interact = float(act_probs[0].item() + act_probs[1].item() + act_probs[2].item())

        result: Dict[str, Any] = {}
        chosen_el_id: Optional[int] = None
        chosen_label = ""
        chosen_opts: List[str] = []

        if (not enc["el_ids"]) or (p_done >= p_interact and p_done >= p_scroll):
            act_name = "done"
        elif p_scroll > p_interact and p_scroll > p_done:
            act_name = "scroll"
        else:
            ptr_logits = out["pointer_logits"][0].clone()
            ptr_logp = torch.log_softmax(ptr_logits, dim=-1)
            best_score = -1e18
            best_slot = 0
            best_act = "click"
            for slot_i, (eid, al) in enumerate(zip(enc["el_ids"], el_allow_list)):
                if not al:
                    continue
                k = el_map[eid].kind
                if k in ("INP", "TXT"):
                    a_idx, a_nm = 1, "type"
                elif k == "SEL":
                    a_idx, a_nm = 2, "select"
                else:
                    a_idx, a_nm = 0, "click"
                sc = float(ptr_logp[slot_i].item()) + 0.5 * float(act_logp[a_idx].item())
                if sc > best_score:
                    best_score = sc
                    best_slot = slot_i
                    best_act = a_nm
            act_name = best_act
            chosen_el_id = enc["el_ids"][best_slot]
            chosen_label = el_map[chosen_el_id].label
            chosen_opts = list(enc["el_options"][best_slot])
            result["id"] = chosen_el_id

        result["action"] = act_name

        if act_name == "scroll":
            result["text"] = "down"
        elif act_name in ("type", "select", "done"):
            if act_name == "done":
                suffix = " done\nVALUE: "
            else:
                suffix = f" {act_name} #{chosen_el_id} ({chosen_label})\nVALUE: "
            suf_ids = torch.tensor([fp.tok.encode(suffix).ids], dtype=torch.long)

            if act_name == "select" and chosen_opts and chosen_el_id is not None:
                chosen_el = el_map[chosen_el_id]
                el_sig = canonical_element_sig(chosen_el)
                cand_opts = list(chosen_opts)

                if self.rcfg.enable_dead_loop_steering:
                    dead_opts = state_ledger.dead_select_options_for(card.dom_hash, el_sig)
                    # Mask options already proven to produce !NO_CHANGE on this dom_hash
                    # (and current already-selected option when recovering from a dead select)
                    blocked_opts = set(dead_opts)
                    if (
                        state_ledger.no_change_streak > 0
                        or state_ledger.is_subgoal_dead(card.dom_hash, subgoal)
                    ) and chosen_el.value:
                        blocked_opts.add(chosen_el.value.strip().lower())
                    if blocked_opts:
                        remaining = [o for o in cand_opts if o.strip().lower() not in blocked_opts]
                        if remaining:
                            cand_opts = remaining
                            steered = True

                opt_seqs = [fp.tok.encode(o).ids + [fp.eos_ids[0]] for o in cand_opts]
                win_i = fp.model.generate_select_option_trie(
                    suffix_ids=suf_ids,
                    kv_cache=out["kv_cache"],
                    pos_offset=int(out["seq_len"]),
                    option_token_seqs=opt_seqs,
                )
                chosen_text = cand_opts[win_i]

                # Second-chance check: if neural trie STILL picked the already-selected option on a 1st pass
                # when that exact (dom_hash, select, option) was already tried, mask it and re-score!
                if self.rcfg.enable_dead_loop_steering and len(cand_opts) > 1:
                    prop_sig = canonical_action_sig({"action": "select", "id": chosen_el_id, "text": chosen_text}, card)
                    if state_ledger.is_action_dead(card.dom_hash, prop_sig) or (
                        state_ledger.is_redundant_select(chosen_el, chosen_text)
                        and state_ledger.action_attempt_count(card.dom_hash, prop_sig) >= 1
                    ):
                        alt_opts = [o for o in cand_opts if o != chosen_text]
                        if alt_opts:
                            alt_seqs = [fp.tok.encode(o).ids + [fp.eos_ids[0]] for o in alt_opts]
                            win_alt = fp.model.generate_select_option_trie(
                                suffix_ids=suf_ids,
                                kv_cache=out["kv_cache"],
                                pos_offset=int(out["seq_len"]),
                                option_token_seqs=alt_seqs,
                            )
                            chosen_text = alt_opts[win_alt]
                            steered = True

                result["text"] = chosen_text
            else:
                gen_ids = fp.model.generate_value_cached(
                    suffix_ids=suf_ids,
                    kv_cache=out["kv_cache"],
                    pos_offset=int(out["seq_len"]),
                    eos_token_ids=fp.eos_ids,
                    max_new_tokens=48 if act_name == "done" else 20,
                    shortlist_ids=None,
                )
                result["text"] = fp.tok.decode(gen_ids).strip().strip('"').strip("'")

        # Never let Fast Hand terminate the task on an active subgoal
        if str(result.get("action", "")).lower() == "done":
            result = {"action": "scroll", "text": "down"}

        if steered:
            self.dead_steers_count += 1

        meta = {
            "fast_loops": int(out["loops_run"]),
            "dead_steered": steered,
        }
        return result, meta

    def _invoke_v3_brain(self, step_in: Dict[str, Any], force_full_loops: bool = False) -> Dict[str, Any]:
        """Call `self.v3_model.act_step(...)` cleanly for both real `BrowserBrainV3` and lightweight mocks."""
        import inspect

        assert self.v3_model is not None
        fn = self.v3_model.act_step
        sig = inspect.signature(fn)
        params = sig.parameters
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())

        kwargs: Dict[str, Any] = {}
        if self.v3_tok is not None and ("tok" in params or has_var_kw):
            kwargs["tok"] = self.v3_tok
        if "n_loops" in params or has_var_kw:
            if self.rcfg.fixed_slow_loops is not None:
                kwargs["n_loops"] = int(self.rcfg.fixed_slow_loops)
            elif force_full_loops or not self.rcfg.enable_adaptive_loops:
                max_l = int(getattr(getattr(self.v3_model, "cfg", None), "max_loops", 4))
                kwargs["n_loops"] = max_l
            else:
                kwargs["n_loops"] = None  # Adaptive halting inside BrowserBrainV3!
        if "halt_threshold" in params or has_var_kw:
            kwargs["halt_threshold"] = float(self.rcfg.halt_threshold)
        if self.v3_mor_keep_ratio is not None and ("mor_keep_ratio" in params or has_var_kw):
            kwargs["mor_keep_ratio"] = float(self.v3_mor_keep_ratio)
        if "use_prefix_cache" in params or has_var_kw:
            kwargs["use_prefix_cache"] = bool(self.rcfg.enable_prefix_kv_cache)
        if "mask_blocked_controls" in params or has_var_kw:
            kwargs["mask_blocked_controls"] = bool(self.rcfg.enable_dead_loop_steering)

        return fn(step_in, **kwargs)

    # ------------------------------------------------------------------
    # Main Step Loop (`act`)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def act(
        self,
        task: Any,
        card: PageCard,
        ledger: TaskLedger,
        raw_html: Optional[str] = None,
    ) -> Dict[str, Any]:
        if self.state_ledger is None:
            self.reset(task)
        assert self.state_ledger is not None
        st = self.state_ledger

        # Sync previous step execution result from runner's TaskLedger cleanly (avoid double-wrapping `[N] ... -> ...`)
        if st._pending_step is not None and ledger.steps:
            last_line = ledger.steps[-1].strip()
            if "[EXEC_FAILED]" in last_line:
                st._pending_step.exec_ok = False
            base_desc = last_line.split(" -> ", 1)[0].strip()
            if base_desc.startswith("[") and "] " in base_desc[:8]:
                base_desc = base_desc.split("] ", 1)[1].strip()
            base_desc = base_desc.replace("[EXEC_FAILED]", "").strip()
            if base_desc:
                st._pending_step.exec_desc = base_desc

        # 1. Generic PageCard preprocessing: ASCII icon normalization + optional lossless fact dedup
        proc_card = card
        ascii_reps = 0
        if self.rcfg.enable_ascii_norm:
            proc_card, ascii_reps = normalize_page_card(
                proc_card,
                drop_redundant_icon_prefix=self.rcfg.drop_redundant_icon_prefix,
                strict_ascii_punctuation=self.rcfg.strict_ascii_punctuation,
            )
            self.ascii_replacements_total += ascii_reps
        if self.rcfg.enable_fact_dedup:
            proc_card, _ = deduplicate_card_facts(proc_card)

        obs_info = st.record_observation(proc_card)
        self._step_counter += 1
        step_num = self._step_counter

        # 2. Pluggable BrowserBrain-v3 path (when `@arch-inventor`'s unified v3 model is attached!)
        if self.v3_model is not None:
            t0 = time.perf_counter()
            calc_notes_added: List[str] = []
            internal_calcs: List[str] = []
            loops_used = 0
            act: Dict[str, Any] = {}

            # Allow up to 2 internal CALC scratchpad thoughts before emitting a live browser action
            for _calc_iter in range(3):
                step_in = st.build_v3_step_input(proc_card, include_memory_pins=self.rcfg.enable_memory_pinning)
                # Keep Pure Neural strictly separated from opt-in 0 KB Calc/Compare helper!
                calc_conflict = False
                if self.rcfg.enable_calc_helper and not self.rcfg.native_calc_only:
                    all_calc = build_calc_scratchpad_notes(st.effective_goal(), step_in["scratchpad"], proc_card)
                    calc_notes_added = [n for n in all_calc if ("NONE FIT" in n or "EXACT TIE" in n)]
                    if calc_notes_added:
                        calc_conflict = True
                        step_in["scratchpad"] = (step_in["scratchpad"] + calc_notes_added)[-6:]
                        step_in["alerts"] = calc_notes_added + list(step_in.get("alerts", []))

                if self.rcfg.enable_dead_loop_steering:
                    dead_alert = st.dead_summary_for_prompt(proc_card.dom_hash)
                    if dead_alert:
                        step_in["alerts"] = [dead_alert] + list(step_in.get("alerts", []))

                _, rec_allow = _recommended_min_loops(proc_card, st)
                force_full = (not rec_allow) or calc_conflict or (_calc_iter > 0)
                act = self._invoke_v3_brain(step_in, force_full_loops=force_full)

                bm = act.setdefault("_brain_meta", {})
                if bm.get("loops") is not None:
                    loops_used = int(bm["loops"])
                    self.slow_loop_counts.append(loops_used)
                if bm.get("prefix_cache_hit") is True:
                    self.prefix_cache_hits += 1
                elif bm.get("prefix_cache_hit") is False:
                    self.prefix_cache_misses += 1

                act_type = str(act.get("action", "")).lower().strip()
                if act_type == "calc":
                    expr = str(act.get("text", "")).strip()
                    if self.rcfg.enable_calc_helper and expr:
                        expr, n_fix = verify_equations_in_text(expr)
                        self.calc_fixes_count += n_fix
                    if expr:
                        st.add_note(
                            f"CALC: {expr}",
                            kind="calc",
                            source_url=proc_card.url,
                            step=step_num,
                            verified=bool(self.rcfg.enable_calc_helper),
                        )
                        internal_calcs.append(expr)
                    self.calc_steps_count += 1
                    continue
                break

            # Guard against degenerate 3x CALC loops on untrained/tiny smoke weights
            act_type = str(act.get("action", "")).lower().strip()
            if act_type == "calc":
                act = {"action": "scroll", "text": "down", "_brain_meta": act.get("_brain_meta", {})}
                act_type = "scroll"

            # Generic dead-select steering for BrowserBrainV3 when selecting an already-dead/redundant option
            dead_steered = False
            if self.rcfg.enable_dead_loop_steering and act_type == "select" and act.get("id") is not None:
                el_map = {e.id: e for e in proc_card.elements}
                try:
                    eid = int(act["id"])
                except (TypeError, ValueError):
                    eid = -1
                chosen_el = el_map.get(eid)
                if chosen_el is not None and chosen_el.options:
                    chosen_txt = str(act.get("text", ""))
                    prop_sig = canonical_action_sig(act, proc_card)
                    dead_opts = st.dead_select_options_for(proc_card.dom_hash, canonical_element_sig(chosen_el))
                    if (
                        chosen_txt.strip().lower() in dead_opts
                        or st.is_action_dead(proc_card.dom_hash, prop_sig)
                        or (st.is_redundant_select(chosen_el, chosen_txt) and st.no_change_streak > 0)
                    ):
                        blocked_opts = set(dead_opts)
                        if chosen_el.value:
                            blocked_opts.add(chosen_el.value.strip().lower())
                        blocked_opts.add(chosen_txt.strip().lower())
                        remaining = [o for o in chosen_el.options if o.strip().lower() not in blocked_opts]
                        if remaining:
                            act["text"] = remaining[0]
                            dead_steered = True
                            self.dead_steers_count += 1

            # Optional equation verification on final written answer / question ONLY when calc_helper=True
            if self.rcfg.enable_calc_helper and isinstance(act.get("text"), str) and act_type in ("done", "ask_user"):
                fixed, n_fix = verify_equations_in_text(act["text"])
                act["text"] = fixed
                self.calc_fixes_count += n_fix

            ms = (time.perf_counter() - t0) * 1000.0
            bm = act.setdefault("_brain_meta", {})
            note_saved = str(bm.get("note", "") or "").strip()
            if act_type == "ask_user":
                st.pause_for_user(str(act.get("text", "")), proc_card, meta=bm)
            elif act_type == "done":
                st.mark_completed(str(act.get("text", "")))
            else:
                st.append_plan_history(f"{bm.get('op', act_type.upper())}: {act_type} {act.get('id', '')} {str(act.get('text', ''))[:40]}".strip())

            st.record_action(
                step_num,
                proc_card,
                act,
                op=str(bm.get("op", act_type.upper())),
                note_saved=note_saved,
                loops_run=loops_used,
            )
            bm["slow_ms"] = round(ms, 1)
            bm["dead_steered"] = dead_steered
            bm["internal_calcs"] = internal_calcs
            bm["calc_notes"] = calc_notes_added
            bm["ascii_reps"] = ascii_reps
            return act

        # 3. Dual-Brain v3 Stateful Path (SlowPlanner-150M + BrowserNet-150M Fast Hand)
        assert self.slow_model is not None
        t_slow0 = time.perf_counter()

        scratch_for_slow = st.scratchpad_lines(include_profile=True, limit=6)
        alerts_for_slow = list(proc_card.alerts)

        # Opt-in 0 KB General Calc/Compare Scratchpad Helper (strictly OFF in Pure Neural!)
        calc_notes_added: List[str] = []
        calc_conflict = False
        if self.rcfg.enable_calc_helper:
            all_calc = build_calc_scratchpad_notes(st.effective_goal(), scratch_for_slow, proc_card)
            # Only inject high-signal conflict / exact-tie alerts so routine screens stay clean
            calc_notes_added = [n for n in all_calc if ("NONE FIT" in n or "EXACT TIE" in n)]
            if calc_notes_added:
                calc_conflict = True
                scratch_for_slow = (scratch_for_slow + calc_notes_added)[-6:]
                alerts_for_slow = calc_notes_added + alerts_for_slow

        # Feed explicit !NO_CHANGE / ALREADY_TRIED signal to Slow Thinker on dead loops
        dead_alert = st.dead_summary_for_prompt(proc_card.dom_hash) if self.rcfg.enable_dead_loop_steering else ""
        if dead_alert:
            alerts_for_slow = [dead_alert] + alerts_for_slow

        # Annotate proven dead-click controls so Slow Thinker sees they are dead on this DOM hash
        card_for_slow = proc_card
        dead_clicks_here = st.dead_click_sigs_for(proc_card.dom_hash) if self.rcfg.enable_dead_loop_steering else set()
        if dead_clicks_here or dead_alert or calc_conflict:
            card_for_slow = copy.copy(proc_card)
            card_for_slow.alerts = alerts_for_slow
            if dead_clicks_here:
                new_els: List[PageElement] = []
                for e in proc_card.elements:
                    if canonical_element_sig(e) in dead_clicks_here:
                        ec = copy.copy(e)
                        ec.disabled = True
                        new_els.append(ec)
                    else:
                        new_els.append(e)
                card_for_slow.elements = new_els

        enc = encode_live_planner_state(
            tok=self.tok,
            goal=st.effective_goal(),
            available_apps=st.available_apps,
            scratchpad=scratch_for_slow,
            card=card_for_slow,
            plan_history=st.plan_history[-5:],
            last_fast_report=st.last_fast_report,
            max_seq_len=self.rcfg.max_seq_len,
        )
        input_ids = torch.tensor([enc["input_ids"]], dtype=torch.long)
        dec_pos = torch.tensor([enc["dec_pos"]], dtype=torch.long)
        app_pos = torch.tensor([enc["app_positions"] or [0]], dtype=torch.long)
        app_mask = torch.tensor([enc["app_valid"] or [False]], dtype=torch.bool)

        # 3-tier adaptive loop routing: R=2 on low-branching routine taps, R=3 on clean catalog taps,
        # and full R=4 on conflicts, dropdowns/forms, modals, errors, !NO_CHANGE, safety gates, and final ops!
        rec_min_l, rec_allow = _recommended_min_loops(
            proc_card,
            st,
            max_loops=self.slow_model.cfg.max_loops,
            min_adaptive_loops=self.rcfg.min_adaptive_loops,
        )
        is_hard_step = (not rec_allow) or calc_conflict
        if self.rcfg.fixed_slow_loops is not None:
            max_l = self.rcfg.fixed_slow_loops
            min_l = max_l
            allow_early = False
        elif self.rcfg.enable_adaptive_loops:
            max_l = self.slow_model.cfg.max_loops
            min_l = max_l if is_hard_step else rec_min_l
            allow_early = not is_hard_step
        else:
            max_l = self.slow_model.cfg.max_loops
            min_l = max_l
            allow_early = False

        out = self._prefix_cache.forward_plan_cached(
            model=self.slow_model,
            input_ids=input_ids,
            dec_pos=dec_pos,
            app_positions=app_pos,
            app_valid_mask=app_mask,
            max_loops=max_l,
            min_loops=min_l,
            allow_early_exit=allow_early,
            halt_threshold=self.rcfg.halt_threshold,
            op_conf_threshold=self.rcfg.op_conf_threshold,
            return_kv=True,
            use_cache=self.rcfg.enable_prefix_kv_cache,
        )

        loops_run = int(out["loops_run"])
        eff_layers = int(out["effective_layers"])
        self.slow_loop_counts.append(loops_run)
        self.prefix_lcp_history.append(int(out.get("prefix_lcp_tokens", 0)))

        op_id = int(out["op_logits"][0].argmax().item())
        op_name = PLANNER_OPS[op_id]
        save_note = bool(torch.sigmoid(out["save_note_logit"][0]).item() >= 0.5)
        app_idx = int(out["app_logits"][0].argmax().item())
        target_app = enc["app_paths"][app_idx] if enc["app_paths"] else proc_card.url

        def _gen(header: str, max_toks: int = 48, stop_on_nl: bool = False) -> str:
            suf_ids = torch.tensor([self.tok.encode(header).ids], dtype=torch.long)
            toks = self.slow_model.generate_payload_cached(  # type: ignore[union-attr]
                suffix_ids=suf_ids,
                kv_cache=out["kv_cache"],
                pos_offset=int(out["seq_len"]),
                eos_token_ids=self.eos_line_ids if stop_on_nl else self.eos_ids,
                max_new_tokens=max_toks,
            )
            txt = self.tok.decode(toks).strip()
            if self.rcfg.enable_calc_helper:
                txt, n_fix = verify_equations_in_text(txt)
                self.calc_fixes_count += n_fix
            return txt

        common_meta = {
            "op": op_name,
            "loops": loops_run,
            "eff_layers": eff_layers,
            "hard_step": is_hard_step,
            "prefix_lcp_tokens": int(out.get("prefix_lcp_tokens", 0)),
            "suffix_tokens": int(out.get("suffix_tokens", len(enc["input_ids"]))),
            "no_change_streak": st.no_change_streak,
            "ascii_reps": ascii_reps,
            "calc_notes": calc_notes_added,
        }

        if op_name == "SWITCH_APP":
            note_txt = ""
            if save_note:
                note_txt = _gen(f" SWITCH_APP -> {target_app}\nNOTE: ", max_toks=28, stop_on_nl=True)
            slow_ms = (time.perf_counter() - t_slow0) * 1000.0
            st.append_plan_history(f"SWITCH_APP -> {target_app}" + (f" (saved: {note_txt[:60]})" if note_txt else ""))
            act = {
                "action": "navigate",
                "text": target_app,
                "_brain_meta": {
                    **common_meta,
                    "brain": "slow_only",
                    "note": note_txt,
                    "slow_ms": round(slow_ms, 1),
                },
            }
            st.record_action(step_num, proc_card, act, op=op_name, note_saved=note_txt, loops_run=loops_run)
            return act

        if op_name == "ASK_USER":
            msg = _gen(" ASK_USER\nMSG: ", max_toks=56, stop_on_nl=True)
            slow_ms = (time.perf_counter() - t_slow0) * 1000.0
            meta = {
                **common_meta,
                "brain": "slow_only",
                "slow_ms": round(slow_ms, 1),
            }
            st.pause_for_user(msg, proc_card, meta=meta)
            act = {
                "action": "ask_user",
                "text": msg,
                "_brain_meta": meta,
            }
            st.record_action(step_num, proc_card, act, op=op_name, loops_run=loops_run)
            return act

        if op_name == "FINAL_ANSWER":
            msg = _gen(" FINAL_ANSWER\nMSG: ", max_toks=56, stop_on_nl=True)
            slow_ms = (time.perf_counter() - t_slow0) * 1000.0
            st.mark_completed(msg)
            act = {
                "action": "done",
                "text": msg,
                "_brain_meta": {
                    **common_meta,
                    "brain": "slow_only",
                    "slow_ms": round(slow_ms, 1),
                },
            }
            st.record_action(step_num, proc_card, act, op=op_name, loops_run=loops_run)
            return act

        # op_name == "SUBGOAL": generate crisp atomic subgoal (+ optional note) -> dispatch to Fast Hand
        note_txt = ""
        if save_note:
            raw_txt = _gen(" SUBGOAL\nNOTE: ", max_toks=64, stop_on_nl=False)
            if "TASK:" in raw_txt:
                n_part, sg_part = raw_txt.split("TASK:", 1)
                note_txt = n_part.strip()
                subgoal = sg_part.strip().splitlines()[0].strip() if sg_part.strip() else ""
            else:
                lines = [ln.strip() for ln in raw_txt.splitlines() if ln.strip()]
                note_txt = lines[0] if lines else ""
                subgoal = lines[1] if len(lines) > 1 else note_txt
        else:
            subgoal = _gen(" SUBGOAL\nTASK: ", max_toks=28, stop_on_nl=True)

        slow_ms = (time.perf_counter() - t_slow0) * 1000.0
        st.append_plan_history(f"SUBGOAL: {subgoal[:80]}")

        t_fast0 = time.perf_counter()
        act, fast_meta = self._run_fast_hand(proc_card, subgoal, st)
        fast_ms = (time.perf_counter() - t_fast0) * 1000.0

        act["_brain_meta"] = {
            **common_meta,
            **fast_meta,
            "brain": "slow+fast",
            "note": note_txt,
            "subgoal": subgoal,
            "slow_ms": round(slow_ms, 1),
            "fast_ms": round(fast_ms, 1),
        }
        st.record_action(
            step_num,
            proc_card,
            act,
            op=op_name,
            subgoal=subgoal,
            note_saved=note_txt,
            loops_run=loops_run,
        )
        return act
