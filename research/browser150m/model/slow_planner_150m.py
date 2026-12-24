"""SlowPlanner-150M: Ultra-Compact Looped Transformer Slow Thinker for Mobile Dual-Brain Agents.

Architecture built directly from verified 2025-2026 tiny looped-model research:
1. Decoupled Prelude (layers 0..3) + Shared Looped Core (layers 4..25 x R) + Coda (layers 26..29)
   (HelixLoop / Huginn): R=1 gives exact 30L Non-Looped control; R=4..6 gives 96L-140L effective
   reasoning depth from ~138M weights (~134 MB with AVX-512 W8-PC!).
2. STRM Channel-Wise Gated Input-Anchor Recurrence (Simpler Tiny Recursive Models, Nov 2026):
   Preserves Prelude input anchor h_0 via learned per-channel EMA/gating so fast channels iterate
   arithmetic/comparisons while slow channels keep user goals & constraints stable across 4-6 loops.
3. Per-Loop Low-Rank Specializers + Mid-Core FiLM (Loop-LoRA, Oct 2026):
   Zero-initialized rank-16 adapters + FiLM scales per loop r=2..R so Pass 1 starts bit-for-bit
   identical to 2T-token pretrained SmolLM2-135M, while deeper loops specialize cleanly without collapse.
4. IBM LPT Shared Working-Memory KV Writing (Dec 2026):
   Prefill loops the full Planner State Card R times and keeps ONLY the final deep-looped 1x KV cache;
   the concise payload writer (NOTE / SUBGOAL / ASK_USER / FINAL_ANSWER) then decodes in 1 fast 30L
   pass per token reading the 140L-reasoned working memory — exact train-test mathematical parity!
5. Direct Surgical Planning Heads:
   - op_head (4-way): SWITCH_APP | SUBGOAL | ASK_USER | FINAL_ANSWER
   - app_pointer (bilinear): direct pointer over live AVAILABLE_APPS
   - save_note_head (binary): whether to save a cross-app fact to Scratchpad
   - halt_head (adaptive halting): calibrated loop-exit confidence
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from research.browser150m.model.browsernet_150m import (
    BrowserNet150Config,
    LlamaLayer,
    LlamaRMSNorm,
    build_llama_rope,
)

PLANNER_OPS = ["SWITCH_APP", "SUBGOAL", "ASK_USER", "FINAL_ANSWER"]
PLANNER_OP_TO_ID = {op: i for i, op in enumerate(PLANNER_OPS)}


@dataclass
class SlowPlannerConfig:
    vocab_size: int = 49152
    d_model: int = 576
    intermediate_size: int = 1536
    n_layers: int = 30
    n_heads: int = 9
    n_kv_heads: int = 3
    rope_theta: float = 100000.0
    rms_norm_eps: float = 1e-5
    max_seq_len: int = 1536
    # Decoupled Prelude [0, core_start) | Shared Looped Core [core_start, core_end) | Coda [core_end, n_layers)
    core_start: int = 4
    core_end: int = 26          # 22 shared reasoning layers!
    max_loops: int = 4          # 1 = Non-Looped Control (30L); 4 = 96L; 6 = 140L!
    loop_adapter_rank: int = 16
    n_ops: int = 4              # SWITCH_APP, SUBGOAL, ASK_USER, FINAL_ANSWER


class STRMAnchorGate(nn.Module):
    """Channel-wise gated input-anchor mixing + zero-init rank-r Loop-LoRA for loop r >= 2."""

    def __init__(self, d_model: int, rank: int) -> None:
        super().__init__()
        self.norm_h = LlamaRMSNorm(d_model)
        self.norm_0 = LlamaRMSNorm(d_model)
        self.gate_proj = nn.Linear(d_model * 2, d_model, bias=True)
        # Initialize gate to ~0.14 deep state + ~0.86 fresh Prelude anchor h_0 so pretrained
        # core layers start smoothly in-distribution at Step 0 and learn channel-wise timescales!
        nn.init.zeros_(self.gate_proj.weight)
        nn.init.constant_(self.gate_proj.bias, -1.8)

        self.step_emb = nn.Parameter(torch.zeros(1, 1, d_model))
        self.down = nn.Linear(d_model, rank, bias=False)
        self.up = nn.Linear(rank, d_model, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, h: torch.Tensor, h_0: torch.Tensor) -> torch.Tensor:
        hn = self.norm_h(h)
        h0n = self.norm_0(h_0)
        g = torch.sigmoid(self.gate_proj(torch.cat([hn, h0n], dim=-1)))
        mixed = g * h + (1.0 - g) * h_0
        delta = self.up(F.silu(self.down(hn)))
        return mixed + self.step_emb + delta


class MidCoreLoopSpecializer(nn.Module):
    """Zero-init FiLM scale + rank-r residual adapter applied inside the shared core on loop r >= 2."""

    def __init__(self, d_model: int, rank: int) -> None:
        super().__init__()
        self.norm = LlamaRMSNorm(d_model)
        self.film_scale = nn.Parameter(torch.zeros(1, 1, d_model))
        self.down = nn.Linear(d_model, rank, bias=False)
        self.up = nn.Linear(rank, d_model, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        hn = self.norm(h)
        return h * (1.0 + self.film_scale) + self.up(F.silu(self.down(hn)))


class SlowPlanner150M(nn.Module):
    """~138M-param Dual-Brain Slow Thinker supporting R=1 (Non-Looped) to R=6 (140L Looped)."""

    def __init__(self, cfg: Optional[SlowPlannerConfig] = None) -> None:
        super().__init__()
        self.cfg = cfg or SlowPlannerConfig()
        c = self.cfg

        backbone_cfg = BrowserNet150Config(
            vocab_size=c.vocab_size,
            d_model=c.d_model,
            intermediate_size=c.intermediate_size,
            n_layers=c.n_layers,
            n_heads=c.n_heads,
            n_kv_heads=c.n_kv_heads,
            rope_theta=c.rope_theta,
            rms_norm_eps=c.rms_norm_eps,
            max_seq_len=c.max_seq_len,
        )
        # Exact SmolLM2-135M-Instruct backbone (Prelude + Looped Core + Coda)
        self.embed_tokens = nn.Embedding(c.vocab_size, c.d_model)
        self.layers = nn.ModuleList([LlamaLayer(backbone_cfg) for _ in range(c.n_layers)])
        self.norm = LlamaRMSNorm(c.d_model, c.rms_norm_eps)

        # Looped core modules (empty when max_loops == 1 for pure Non-Looped Control!)
        n_extra = max(0, c.max_loops - 1)
        self.entry_gates = nn.ModuleList([
            STRMAnchorGate(c.d_model, c.loop_adapter_rank) for _ in range(n_extra)
        ])
        self.mid_specializers = nn.ModuleList([
            MidCoreLoopSpecializer(c.d_model, c.loop_adapter_rank) for _ in range(n_extra)
        ])
        self.core_mid = c.core_start + (c.core_end - c.core_start) // 2

        # Direct surgical planning heads
        self.op_head = nn.Sequential(
            nn.Linear(c.d_model, c.d_model),
            nn.SiLU(),
            nn.Linear(c.d_model, c.n_ops),
        )
        self.app_q = nn.Linear(c.d_model, c.d_model, bias=False)
        self.app_k = nn.Linear(c.d_model, c.d_model, bias=False)
        self.app_bias = nn.Linear(c.d_model, 1)

        self.save_note_head = nn.Sequential(
            nn.Linear(c.d_model, 128),
            nn.SiLU(),
            nn.Linear(128, 1),
        )
        self.halt_head = nn.Sequential(
            nn.Linear(c.d_model, 128),
            nn.SiLU(),
            nn.Linear(128, 1),
        )

        cos, sin = build_llama_rope(c.d_model // c.n_heads, c.max_seq_len, c.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def load_smollm2_weights(self, state_dict: Dict[str, torch.Tensor]) -> Tuple[int, int]:
        """Load pretrained SmolLM2-135M-Instruct weights bit-for-bit into backbone."""
        mapped: Dict[str, torch.Tensor] = {}
        for k, v in state_dict.items():
            nk = k[6:] if k.startswith("model.") else k
            if nk == "lm_head.weight":
                continue
            mapped[nk] = v
        missing, unexpected = self.load_state_dict(mapped, strict=False)
        loaded = len(mapped) - len(unexpected)
        return loaded, len(missing)

    def param_summary(self) -> Dict[str, Any]:
        total = sum(p.numel() for p in self.parameters())
        backbone = (
            sum(p.numel() for p in self.embed_tokens.parameters())
            + sum(p.numel() for p in self.layers.parameters())
            + sum(p.numel() for p in self.norm.parameters())
        )
        c = self.cfg
        core_len = c.core_end - c.core_start
        return {
            "backbone_params": backbone,
            "planner_and_loop_params": total - backbone,
            "total_params": total,
            "max_loops": c.max_loops,
            "core_layers": f"{c.core_start}..{c.core_end - 1} ({core_len}L)",
            "effective_layers_range": f"{c.n_layers} -> {c.n_layers + (c.max_loops - 1) * core_len}",
            "est_w8pc_mb": round(total * 1.02 / (1024 * 1024), 1),
        }

    def _run_layer_range(
        self,
        h: torch.Tensor,
        start: int,
        end: int,
        need_kv: bool = False,
        mid_spec: Optional[MidCoreLoopSpecializer] = None,
    ) -> Tuple[torch.Tensor, List[Tuple[torch.Tensor, torch.Tensor, int]]]:
        kvs: List[Tuple[torch.Tensor, torch.Tensor, int]] = []
        for idx in range(start, end):
            if mid_spec is not None and idx == self.core_mid:
                h = mid_spec(h)
            h, kv = self.layers[idx](h, self.rope_cos, self.rope_sin, is_causal=True)
            if need_kv:
                kvs.append(kv)
        return h, kvs

    def _run_coda_and_score(
        self,
        h_core: torch.Tensor,
        dec_pos: torch.Tensor,
        app_positions: torch.Tensor,
        app_valid_mask: torch.Tensor,
        need_kv: bool = False,
    ) -> Tuple[Dict[str, torch.Tensor], torch.Tensor, List[Tuple[torch.Tensor, torch.Tensor, int]]]:
        c = self.cfg
        h_out, coda_kvs = self._run_layer_range(h_core, c.core_end, c.n_layers, need_kv=need_kv)
        b, t, d = h_out.shape
        b_idx = torch.arange(b, device=h_out.device)
        h_dec = self.norm(h_out[b_idx, dec_pos])  # [B, D]

        a = app_positions.shape[1]
        a_idx = app_positions.clamp(0, t - 1).unsqueeze(-1).expand(b, a, d)
        h_apps = self.norm(torch.gather(h_out, 1, a_idx))  # [B, A, D]

        op_logits = self.op_head(h_dec)
        q = self.app_q(h_dec).unsqueeze(1)
        k = self.app_k(h_apps)
        app_logits = (q * k).sum(dim=-1) / math.sqrt(d) + self.app_bias(h_apps).squeeze(-1)
        app_logits = app_logits.masked_fill(~app_valid_mask, -1e9)

        save_note_logit = self.save_note_head(h_dec).squeeze(-1)
        halt_logit = self.halt_head(h_dec).squeeze(-1)
        scores = {
            "op_logits": op_logits,
            "app_logits": app_logits,
            "save_note_logit": save_note_logit,
            "halt_logit": halt_logit,
            "halt_prob": torch.sigmoid(halt_logit),
            "h_dec_norm": h_dec,
        }
        return scores, h_out, coda_kvs

    def forward_plan(
        self,
        input_ids: torch.Tensor,           # [B, T]
        dec_pos: torch.Tensor,             # [B]
        app_positions: torch.Tensor,       # [B, A]
        app_valid_mask: torch.Tensor,      # [B, A] bool
        n_loops: Optional[int] = None,     # None = adaptive halt (inference) or max_loops (train)
        halt_threshold: float = 0.85,
        return_all_loops: bool = False,
        return_kv: bool = False,
        use_grad_checkpoint: bool = False,
        capture_loop_states: bool = False,
    ) -> Dict[str, Any]:
        """Run Prelude -> Looped Core (1..R) -> Coda with optional LPT final-loop KV cache."""
        c = self.cfg
        b, t = input_ids.shape
        max_l = c.max_loops if n_loops is None else min(max(1, int(n_loops)), c.max_loops)

        # 1. Decoupled Prelude [0 .. core_start)
        h = self.embed_tokens(input_ids)
        h_0, prelude_kvs = self._run_layer_range(h, 0, c.core_start, need_kv=return_kv)

        # 2. Shared Looped Core [core_start .. core_end) x 1..max_l
        h_core = h_0
        all_outs: List[Dict[str, torch.Tensor]] = []
        captured_dec: List[torch.Tensor] = []
        final_core_kvs: List[Tuple[torch.Tensor, torch.Tensor, int]] = []
        final_coda_kvs: List[Tuple[torch.Tensor, torch.Tensor, int]] = []
        loops_run = 0

        for loop_idx in range(max_l):
            is_last_planned = (loop_idx == max_l - 1)
            need_kv_now = return_kv and (is_last_planned or (n_loops is None and b == 1))

            if loop_idx > 0:
                h_in = self.entry_gates[loop_idx - 1](h_core, h_0)
                mid_spec = self.mid_specializers[loop_idx - 1]
            else:
                h_in = h_core
                mid_spec = None

            if use_grad_checkpoint and self.training and not need_kv_now:
                def _core_fn(x: torch.Tensor, _ms=mid_spec) -> torch.Tensor:
                    out_x, _ = self._run_layer_range(x, c.core_start, c.core_end, need_kv=False, mid_spec=_ms)
                    return out_x

                h_core = grad_checkpoint(_core_fn, h_in, use_reentrant=False)
                core_kvs = []
            else:
                h_core, core_kvs = self._run_layer_range(
                    h_in, c.core_start, c.core_end, need_kv=need_kv_now, mid_spec=mid_spec
                )

            loops_run = loop_idx + 1
            need_score_now = return_all_loops or is_last_planned or (n_loops is None and b == 1) or capture_loop_states
            if need_score_now:
                if use_grad_checkpoint and self.training and not need_kv_now:
                    def _coda_fn(x: torch.Tensor) -> torch.Tensor:
                        out_x, _ = self._run_layer_range(x, c.core_end, c.n_layers, need_kv=False)
                        return out_x

                    h_out = grad_checkpoint(_coda_fn, h_core, use_reentrant=False)
                    coda_kvs = []
                    b_idx = torch.arange(b, device=h_out.device)
                    h_dec = self.norm(h_out[b_idx, dec_pos])
                    a = app_positions.shape[1]
                    a_idx = app_positions.clamp(0, t - 1).unsqueeze(-1).expand(b, a, c.d_model)
                    h_apps = self.norm(torch.gather(h_out, 1, a_idx))
                    op_logits = self.op_head(h_dec)
                    app_logits = (
                        (self.app_q(h_dec).unsqueeze(1) * self.app_k(h_apps)).sum(dim=-1) / math.sqrt(c.d_model)
                        + self.app_bias(h_apps).squeeze(-1)
                    ).masked_fill(~app_valid_mask, -1e9)
                    halt_logit = self.halt_head(h_dec).squeeze(-1)
                    scores = {
                        "op_logits": op_logits,
                        "app_logits": app_logits,
                        "save_note_logit": self.save_note_head(h_dec).squeeze(-1),
                        "halt_logit": halt_logit,
                        "halt_prob": torch.sigmoid(halt_logit),
                        "h_dec_norm": h_dec,
                    }
                else:
                    scores, h_out, coda_kvs = self._run_coda_and_score(
                        h_core, dec_pos, app_positions, app_valid_mask, need_kv=need_kv_now
                    )
                all_outs.append(scores)
                if capture_loop_states:
                    captured_dec.append(scores["h_dec_norm"].detach().clone())
                if need_kv_now:
                    final_core_kvs = core_kvs
                    final_coda_kvs = coda_kvs

                # Adaptive early halting during single-item inference
                if (
                    not return_all_loops
                    and n_loops is None
                    and not self.training
                    and b == 1
                    and float(scores["halt_prob"].item()) >= halt_threshold
                ):
                    break

        final = all_outs[-1]
        full_kv = (prelude_kvs + final_core_kvs + final_coda_kvs) if return_kv else None
        return {
            **final,
            "loops_run": loops_run,
            "effective_layers": c.n_layers + (loops_run - 1) * (c.core_end - c.core_start),
            "all_loop_outputs": all_outs if return_all_loops else None,
            "captured_dec_states": captured_dec if capture_loop_states else None,
            "kv_cache": full_kv,
            "seq_len": t,
        }

    def forward_lpt_writer_from_kv(
        self,
        prefix_kvs: List[Tuple[torch.Tensor, torch.Tensor, int]],  # 30 layers of (k_p, v_p, p_len)
        prefix_lens: torch.Tensor,         # [B_w] true prefix lengths
        payload_ids: torch.Tensor,         # [B_w, S] header + target payload + eos
        payload_tgt_mask: torch.Tensor,    # [B_w, S] bool True strictly on target payload + eos
        row_indices: Optional[torch.Tensor] = None,  # optional [B_w] indices into prefix_kvs batch dim
    ) -> torch.Tensor:
        """Fast 1-pass 30L payload writer loss reusing already-computed deep-looped prefix KV cache!"""
        c = self.cfg
        b = payload_ids.shape[0]
        p_len = int(prefix_kvs[0][0].shape[2])
        s_len = payload_ids.shape[1]
        device = payload_ids.device

        p_idx = torch.arange(p_len, device=device).unsqueeze(0)
        prefix_valid = (p_idx < prefix_lens.unsqueeze(1))
        q_idx = torch.arange(s_len, device=device).unsqueeze(1)
        k_pay = torch.arange(s_len, device=device).unsqueeze(0)
        pay_causal = (k_pay <= q_idx).unsqueeze(0).expand(b, s_len, s_len)
        attn_mask = torch.cat(
            [prefix_valid.unsqueeze(1).expand(b, s_len, p_len), pay_causal], dim=-1
        ).unsqueeze(1)

        h_pay = self.embed_tokens(payload_ids[:, :-1])
        s_in = h_pay.shape[1]
        attn_mask_in = attn_mask[:, :, :s_in, : p_len + s_in]
        pay_pos = prefix_lens.unsqueeze(1) + torch.arange(s_in, device=device).unsqueeze(0)
        pay_cos = self.rope_cos[pay_pos].unsqueeze(1).to(h_pay.dtype)
        pay_sin = self.rope_sin[pay_pos].unsqueeze(1).to(h_pay.dtype)

        for layer_idx, layer in enumerate(self.layers):
            k_p, v_p, _ = prefix_kvs[layer_idx]
            if row_indices is not None:
                k_p = k_p[row_indices]
                v_p = v_p[row_indices]
            ln_x = layer.input_layernorm(h_pay)
            attn = layer.self_attn
            q = attn.q_proj(ln_x).view(b, s_in, attn.n_heads, attn.head_dim).transpose(1, 2)
            k = attn.k_proj(ln_x).view(b, s_in, attn.n_kv_heads, attn.head_dim).transpose(1, 2)
            v = attn.v_proj(ln_x).view(b, s_in, attn.n_kv_heads, attn.head_dim).transpose(1, 2)
            half = attn.head_dim // 2
            q = (q * pay_cos) + (torch.cat((-q[..., half:], q[..., :half]), dim=-1) * pay_sin)
            k = (k * pay_cos) + (torch.cat((-k[..., half:], k[..., :half]), dim=-1) * pay_sin)
            k_all = torch.cat([k_p, k], dim=2)
            v_all = torch.cat([v_p, v], dim=2)
            if attn.n_rep > 1:
                try:
                    ao = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=attn_mask_in, is_causal=False, enable_gqa=True)
                except TypeError:
                    ao = F.scaled_dot_product_attention(
                        q, k_all.repeat_interleave(attn.n_rep, dim=1), v_all.repeat_interleave(attn.n_rep, dim=1),
                        attn_mask=attn_mask_in, is_causal=False,
                    )
            else:
                ao = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=attn_mask_in, is_causal=False)
            ao = ao.transpose(1, 2).contiguous().view(b, s_in, c.d_model)
            h_pay = h_pay + attn.o_proj(ao)
            h_pay = h_pay + layer.mlp(layer.post_attention_layernorm(h_pay))

        logits = F.linear(self.norm(h_pay), self.embed_tokens.weight)
        targets = payload_ids[:, 1:].masked_fill(~payload_tgt_mask[:, 1:], -100)
        return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), ignore_index=-100)

    def forward_lpt_writer_loss(
        self,
        prefix_ids: torch.Tensor,          # [B, P] prompt tokens (padded on right if needed)
        prefix_lens: torch.Tensor,         # [B] true lengths of prefix before payload
        payload_ids: torch.Tensor,         # [B, S] header + target payload + eos (starts right after prefix)
        payload_tgt_mask: torch.Tensor,    # [B, S] bool True strictly on target payload + eos tokens
        n_loops: int,
        use_grad_checkpoint: bool = False,
    ) -> torch.Tensor:
        """IBM LPT Shared Working-Memory Writer Loss (computes deep-looped KV then delegates)."""
        c = self.cfg
        h = self.embed_tokens(prefix_ids)
        h_0, prelude_kvs = self._run_layer_range(h, 0, c.core_start, need_kv=True)
        h_core = h_0
        core_kvs: List[Tuple[torch.Tensor, torch.Tensor, int]] = []
        max_l = min(max(1, int(n_loops)), c.max_loops)
        for loop_idx in range(max_l):
            is_last = (loop_idx == max_l - 1)
            if loop_idx > 0:
                h_in = self.entry_gates[loop_idx - 1](h_core, h_0)
                mid_spec = self.mid_specializers[loop_idx - 1]
            else:
                h_in = h_core
                mid_spec = None
            if use_grad_checkpoint and self.training and not is_last:
                def _cfn(x: torch.Tensor, _ms=mid_spec) -> torch.Tensor:
                    ox, _ = self._run_layer_range(x, c.core_start, c.core_end, need_kv=False, mid_spec=_ms)
                    return ox

                h_core = grad_checkpoint(_cfn, h_in, use_reentrant=False)
            else:
                h_core, core_kvs = self._run_layer_range(
                    h_in, c.core_start, c.core_end, need_kv=is_last, mid_spec=mid_spec
                )
        _, coda_kvs = self._run_layer_range(h_core, c.core_end, c.n_layers, need_kv=True)
        prefix_kvs = prelude_kvs + core_kvs + coda_kvs
        return self.forward_lpt_writer_from_kv(prefix_kvs, prefix_lens, payload_ids, payload_tgt_mask)

    @torch.no_grad()
    def generate_payload_cached(
        self,
        suffix_ids: torch.Tensor,          # [1, S] e.g. "\nOP: ASK_USER\nPAYLOAD: "
        kv_cache: List[Tuple[torch.Tensor, torch.Tensor, int]],
        pos_offset: int,
        eos_token_ids: Tuple[int, ...],
        max_new_tokens: int = 40,
    ) -> List[int]:
        """Fast 1x-KV autoregressive writer reading the deep R-looped working memory!"""
        cur_ids = suffix_ids
        cur_pos = pos_offset
        max_total = pos_offset + suffix_ids.shape[1] + max_new_tokens + 2
        cur_kv = []
        for k0, v0, ln in kv_cache:
            kb = torch.empty((k0.shape[0], k0.shape[1], max_total, k0.shape[3]), dtype=k0.dtype, device=k0.device)
            vb = torch.empty((v0.shape[0], v0.shape[1], max_total, v0.shape[3]), dtype=v0.dtype, device=v0.device)
            kb[:, :, :ln, :] = k0
            vb[:, :, :ln, :] = v0
            cur_kv.append((kb, vb, ln))

        out_tokens: List[int] = []
        use_quant_lm = hasattr(self.embed_tokens, "lm_logits")

        for _ in range(max_new_tokens):
            h = self.embed_tokens(cur_ids)
            for idx, layer in enumerate(self.layers):
                h, cur_kv[idx] = layer(
                    h, self.rope_cos, self.rope_sin, is_causal=True, kv_cache=cur_kv[idx], pos_offset=cur_pos
                )
            cur_pos += cur_ids.shape[1]
            hn = self.norm(h[:, -1, :])
            if use_quant_lm:
                logits = self.embed_tokens.lm_logits(hn, None)
            else:
                logits = F.linear(hn, self.embed_tokens.weight)
            nxt = int(logits.argmax(dim=-1).item())
            if nxt in eos_token_ids:
                break
            out_tokens.append(nxt)
            cur_ids = torch.tensor([[nxt]], dtype=torch.long, device=suffix_ids.device)
        return out_tokens
