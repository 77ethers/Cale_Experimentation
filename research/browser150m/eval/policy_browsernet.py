"""Live 4-Core CPU Inference Policy for BrowserNet-150M (Nuts 1, 2, 4, 6, 8 combined).

Key features:
- Zero text generation for click/scroll (~75-80% of browser steps): 1 forward pass -> Action + Pointer + Critic!
- Adaptive Looped Core (30L -> 48L -> 66L): exits at 30L on high-confidence clicks, loops deeper on hard steps!
- Nut 6 Speed-as-Intelligence: if the previous click hit !NO_CHANGE or uncertainty is high, forces deeper loop
  (Loop 2-3) and masks dead-end buttons directly to -inf inside the Pointer Head!
- KV-Cached Micro-Writer: ONLY runs when action is `type`, `select`, or `done` — reusing the full Page Card KV
  cache so generating `"Maya Patel"` or `"$102.75"` takes just 4-10 tiny decode steps!
- Nut 8 CPU Speed: supports PyTorch dynamic INT8 linear quantization (`quantize_int8=True`) on 4 CPU threads!
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple

import torch

from research.browser150m.arena.tasks import ArenaTask
from research.browser150m.harness.ledger import TaskLedger
from research.browser150m.harness.page_card import PageCard
from research.browser150m.model.browsernet_150m import ACTION_NAMES, BrowserNet150Config, BrowserNet150Surgical
from research.browser150m.model.surgical_encoder import encode_live_card, load_smollm2_tokenizer


class BrowserNet150Policy:
    """Real 4-core CPU policy wrapping BrowserNet150Surgical."""

    def __init__(
        self,
        ckpt_path: str,
        n_threads: int = 4,
        quantize_int8: bool = True,
        halt_threshold: float = 0.80,
        force_loops: Optional[int] = None,
        enable_critic_boost: bool = True,
        use_shortlist: bool = False,
        name: Optional[str] = None,
    ) -> None:
        torch.set_num_threads(n_threads)
        self.use_page_card = True
        self.strip_injections = True
        self.halt_threshold = halt_threshold
        self.force_loops = force_loops
        self.enable_critic_boost = enable_critic_boost
        self.use_shortlist = use_shortlist
        qtag = "int8" if quantize_int8 else "fp32"
        ltag = f"L{force_loops}" if force_loops else "adapt"
        self.name = name or f"BrowserNet150M_{ltag}_{qtag}_4cpu"

        self.tok = load_smollm2_tokenizer()
        eos_id = self.tok.token_to_id("<|im_end|>")
        nl_id = self.tok.encode("\n").ids[-1]
        self.eos_ids = tuple(x for x in (eos_id, nl_id, 0, 2) if x is not None)

        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg_dict = ckpt.get("config", {})
        self.per_fact_ctx = bool(ckpt.get("per_fact_ctx", False))
        cfg = BrowserNet150Config(**cfg_dict) if cfg_dict else BrowserNet150Config()
        model = BrowserNet150Surgical(cfg)
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        model.eval()

        if quantize_int8:
            model = torch.ao.quantization.quantize_dynamic(
                model, {torch.nn.Linear}, dtype=torch.qint8
            )
        self.model = model
        self.last_stats: Dict[str, Any] = {}
        self.loop_counts: List[int] = []
        self._tried_state_actions: set = set()

        # Nut 1b: Precompute small base token set (digits, dates, symbols, common short answer words)
        base_str = (
            " 0 1 2 3 4 5 6 7 8 9 00 01 02 03 04 05 06 07 08 09 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 "
            "01/01/2026 02/02/2026 03/03/2026 04/04/2026 05/05/2026 06/06/2026 07/04/2026 08/08/2026 09/09/2026 10/10/2026 11/11/2026 12/12/2026 "
            "2025 2026 2027 $ % / - : , . ( ) + @ # ' \" AM PM true false yes no OK Done Saved Confirmed Booked Order "
            "January February March April May June July August September October November December "
            "Monday Tuesday Wednesday Thursday Friday Saturday Sunday is the and for with to from in on at of\n"
        )
        base_ids = set(self.tok.encode(base_str).ids) | set(self.eos_ids)
        self._base_shortlist = sorted(base_ids)

    def reset(self, task: ArenaTask) -> None:
        self.last_stats = {}
        self._tried_state_actions = set()

    @torch.no_grad()
    def act(
        self,
        task: ArenaTask,
        card: PageCard,
        ledger: TaskLedger,
        raw_html: Optional[str] = None,
    ) -> Dict[str, Any]:
        enc = encode_live_card(self.tok, card, ledger, max_seq_len=896, per_fact_ctx=self.per_fact_ctx)
        input_ids = torch.tensor([enc["input_ids"]], dtype=torch.long)
        dec_pos = torch.tensor([enc["dec_pos"]], dtype=torch.long)
        el_pos_list = enc["el_positions"] or [0]
        el_allow_list = list(enc["el_allowed"] or [False])
        # Nut 6c: Mask exact repeated (dom_hash, click, el_id) dead loops if another control is available
        if self.enable_critic_boost and enc["el_ids"]:
            filtered = [
                al and ((card.dom_hash, eid) not in self._tried_state_actions)
                for eid, al in zip(enc["el_ids"], el_allow_list)
            ]
            if any(filtered):
                el_allow_list = filtered
        if not any(el_allow_list) and enc["el_positions"]:
            el_allow_list = [True] * len(el_allow_list)

        el_positions = torch.tensor([el_pos_list], dtype=torch.long)
        el_valid_mask = torch.tensor([el_allow_list], dtype=torch.bool)
        ctx_list = enc["ctx_positions"] or [0]
        ctx_positions = torch.tensor([ctx_list], dtype=torch.long)
        ctx_valid_mask = torch.ones((1, len(ctx_list)), dtype=torch.bool)

        # Nut 6: if last click was !NO_CHANGE, revisiting a state, or an error alert appeared, force deeper looped reasoning!
        loops_arg = self.force_loops
        if loops_arg is None and self.enable_critic_boost:
            revisited = ledger.visited_hashes.get(card.dom_hash, 0) > 1
            if card.no_change_from_prev or revisited or any(a.startswith("ERR:") for a in card.alerts):
                loops_arg = self.model.cfg.max_loops

        out = self.model.forward_decide(
            input_ids=input_ids,
            dec_pos=dec_pos,
            el_positions=el_positions,
            el_valid_mask=el_valid_mask,
            ctx_positions=ctx_positions,
            ctx_valid_mask=ctx_valid_mask,
            n_loops=loops_arg,
            halt_threshold=self.halt_threshold,
            return_all_loops=False,
            return_kv=True,
        )

        loops_run = int(out["loops_run"])
        self.loop_counts.append(loops_run)
        act_probs = torch.softmax(out["action_logits"][0], dim=-1)
        act_idx = int(act_probs.argmax().item())
        act_name = ACTION_NAMES[act_idx]

        if not enc["el_ids"] and act_name in ("click", "type", "select"):
            act_name = "done"

        result: Dict[str, Any] = {"action": act_name}
        chosen_el_id = None
        chosen_label = ""
        chosen_opts: List[str] = []

        if act_name in ("click", "type", "select") and enc["el_ids"]:
            ptr_logits = out["pointer_logits"][0].clone()
            el_map = {e.id: e for e in card.elements}
            if act_name == "type":
                type_mask = torch.tensor(
                    [el_map[eid].kind in ("INP", "TXT") and al for eid, al in zip(enc["el_ids"], el_allow_list)],
                    dtype=torch.bool,
                )
                if type_mask.any():
                    ptr_logits = ptr_logits.masked_fill(~type_mask, -1e9)
            elif act_name == "select":
                sel_mask = torch.tensor(
                    [el_map[eid].kind == "SEL" and al for eid, al in zip(enc["el_ids"], el_allow_list)],
                    dtype=torch.bool,
                )
                if sel_mask.any():
                    ptr_logits = ptr_logits.masked_fill(~sel_mask, -1e9)

            best_slot = int(ptr_logits.argmax().item())
            chosen_el_id = enc["el_ids"][best_slot]
            chosen_label = el_map[chosen_el_id].label
            chosen_opts = enc["el_options"][best_slot]
            result["id"] = chosen_el_id
            if act_name == "click":
                self._tried_state_actions.add((card.dom_hash, chosen_el_id))

        # Nut 4: Zero-token fast exit for click / scroll! Only wake KV-cached Shortlist Micro-Writer for type/select/done!
        if act_name == "scroll":
            result["text"] = "down"
        elif act_name in ("type", "select", "done"):
            if act_name == "done":
                suffix = " done\nVALUE: "
            else:
                suffix = f" {act_name} #{chosen_el_id} ({chosen_label})\nVALUE: "
            suf_ids = torch.tensor([self.tok.encode(suffix).ids], dtype=torch.long)
            shortlist = (
                torch.tensor(sorted(set(enc["input_ids"]) | set(self._base_shortlist)), dtype=torch.long)
                if self.use_shortlist else None
            )
            gen_ids = self.model.generate_value_cached(
                suffix_ids=suf_ids,
                kv_cache=out["kv_cache"],
                pos_offset=int(out["seq_len"]),
                eos_token_ids=self.eos_ids,
                max_new_tokens=20 if act_name == "done" else 14,
                shortlist_ids=shortlist,
            )
            val_txt = self.tok.decode(gen_ids).strip().strip('"').strip("'")
            if act_name == "select" and chosen_opts:
                low = val_txt.lower()
                exact = next((o for o in chosen_opts if o.lower() == low), None)
                fuzzy = exact or next((o for o in chosen_opts if low in o.lower() or o.lower() in low), None)
                val_txt = fuzzy or chosen_opts[0]
            result["text"] = val_txt

        self.last_stats = {
            "loops": loops_run,
            "eff_layers": int(out["effective_layers"]),
            "progress": round(float(out["progress"][0].item()), 3),
            "uncertainty": round(float(out["uncertainty"][0].item()), 3),
        }
        return result
