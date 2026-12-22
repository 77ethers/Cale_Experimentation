"""BrowserNet-150M: Custom ~150M Parameter Adaptive-Depth Looped Pointer-Action-Critic Model.

Nuts & Bolts baked directly into the architecture:
- Nut 1: Factorized tight 24k browser vocabulary (~6.5M params -> 95.6% pure thinking weights!).
- Nut 2: 3-Stage Elastic Architecture (4-layer Prelude + 8-layer Looped Core x 1..4 loops + 3-layer Coda)
         with Deep-Residual Input Injection, per-loop specialization adapters, and Learned Adaptive Halting.
         Gives 15 layers on easy clicks and up to 39 effective layers on hard reasoning steps from ~149M stored params!
- Nut 4: Direct Action Head + Element Pointer Head (scores live [EL] anchors in 1 pass, 0 generated tokens for clicks!)
         + Progress & Uncertainty Critic Head + Tied On-Demand Micro-Text Writer (only for type/done).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class BrowserNetConfig:
    vocab_size: int = 24576
    embed_dim: int = 256        # Factorized word table bottleneck (saves ~150M params vs 250k full emb!)
    d_model: int = 896
    n_heads: int = 14           # head_dim = 64
    n_kv_heads: int = 2         # GQA 7:1 -> tiny KV memory footprint on 4-core CPU
    ffn_dim: int = 2688         # 3.0x SwiGLU width
    n_prelude: int = 4          # Fast Page Reader (runs ONCE)
    n_core: int = 8             # Shared Looped Reasoning Core (runs 1..max_loops times!)
    n_coda: int = 3             # Decision Refinement Coda (runs ONCE)
    max_loops: int = 4          # Effective depth: 15 (1 loop) .. 39 (4 loops) layers!
    loop_adapter_rank: int = 16 # Lightweight per-loop specialization adapter
    n_actions: int = 5          # click, type, select, scroll, done
    max_seq_len: int = 1024
    rope_theta: float = 10000.0
    dropout: float = 0.0


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).type_as(x) * self.weight


def precompute_rope(dim: int, max_seq_len: int, theta: float = 10000.0, device: Optional[torch.device] = None):
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2, device=device, dtype=torch.float32) / dim))
    t = torch.arange(max_seq_len, device=device, dtype=torch.float32)
    angles = torch.outer(t, freqs)
    return torch.cos(angles), torch.sin(angles)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, T, Dh]
    t = x.shape[2]
    c = cos[:t].unsqueeze(0).unsqueeze(0).to(x.dtype)
    s = sin[:t].unsqueeze(0).unsqueeze(0).to(x.dtype)
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    out1 = x1 * c - x2 * s
    out2 = x1 * s + x2 * c
    return torch.stack((out1, out2), dim=-1).flatten(-2)


class GQAttention(nn.Module):
    def __init__(self, cfg: BrowserNetConfig) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.n_rep = self.n_heads // self.n_kv_heads

        self.wq = nn.Linear(cfg.d_model, cfg.n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(cfg.n_heads * self.head_dim, cfg.d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        is_causal: bool = False,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        b, t, d = x.shape
        q = self.wq(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=is_causal)
        out = out.transpose(1, 2).contiguous().view(b, t, d)
        return self.wo(out)


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, ffn_dim: int) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, ffn_dim, bias=False)
        self.w_up = nn.Linear(d_model, ffn_dim, bias=False)
        self.w_down = nn.Linear(ffn_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class TransformerBlock(nn.Module):
    def __init__(self, cfg: BrowserNetConfig) -> None:
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model)
        self.attn = GQAttention(cfg)
        self.norm2 = RMSNorm(cfg.d_model)
        self.ffn = SwiGLU(cfg.d_model, cfg.ffn_dim)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        is_causal: bool = False,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), cos, sin, is_causal=is_causal, attn_mask=attn_mask)
        x = x + self.ffn(self.norm2(x))
        return x


class LoopAdapter(nn.Module):
    """Tiny per-loop low-rank specialization so Loop 1 (reflex) and Loop 4 (deep verify) differ cleanly."""

    def __init__(self, d_model: int, rank: int) -> None:
        super().__init__()
        self.step_bias = nn.Parameter(torch.zeros(1, 1, d_model))
        self.inject_gate = nn.Parameter(torch.tensor(0.25))
        self.down = nn.Linear(d_model, rank, bias=False)
        self.up = nn.Linear(rank, d_model, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, h: torch.Tensor, h_prelude: torch.Tensor) -> torch.Tensor:
        # Deep-residual input injection + tiny specialized modulation
        return h + self.inject_gate * h_prelude + self.step_bias + self.up(F.silu(self.down(h)))


class ElementPointerHead(nn.Module):
    """Nut 4: Direct bilinear pointer scoring all live [EL] controls in ONE pass (0 generated tokens!)."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.scale = 1.0 / math.sqrt(d_model)

    def forward(
        self,
        h_dec: torch.Tensor,           # [B, D]
        h_seq: torch.Tensor,           # [B, T, D]
        el_positions: torch.Tensor,    # [B, M] long indices into T (padded with 0)
        el_valid_mask: torch.Tensor,   # [B, M] bool (True for real allowed live elements)
    ) -> torch.Tensor:
        b, m = el_positions.shape
        d = h_seq.shape[-1]
        idx = el_positions.clamp(min=0, max=h_seq.shape[1] - 1).unsqueeze(-1).expand(b, m, d)
        h_el = torch.gather(h_seq, dim=1, index=idx)  # [B, M, D]
        q = self.q_proj(h_dec).unsqueeze(1)           # [B, 1, D]
        k = self.k_proj(h_el)                         # [B, M, D]
        logits = (q * k).sum(dim=-1) * self.scale     # [B, M]
        logits = logits.masked_fill(~el_valid_mask, -1e9)
        return logits


class BrowserNet150M(nn.Module):
    """~150M-parameter adaptive-depth looped pointer-action-critic browser agent."""

    def __init__(self, cfg: Optional[BrowserNetConfig] = None) -> None:
        super().__init__()
        self.cfg = cfg or BrowserNetConfig()
        c = self.cfg

        # Nut 1: Factorized word lookup table (24k x 256 -> 896)
        self.tok_emb = nn.Embedding(c.vocab_size, c.embed_dim)
        self.emb_up = nn.Linear(c.embed_dim, c.d_model, bias=False)

        # Nut 2: 3-Stage Adaptive Looped Core
        self.prelude = nn.ModuleList([TransformerBlock(c) for _ in range(c.n_prelude)])
        self.core = nn.ModuleList([TransformerBlock(c) for _ in range(c.n_core)])
        self.loop_adapters = nn.ModuleList([LoopAdapter(c.d_model, c.loop_adapter_rank) for _ in range(c.max_loops)])
        self.coda = nn.ModuleList([TransformerBlock(c) for _ in range(c.n_coda)])
        self.final_norm = RMSNorm(c.d_model)

        # Adaptive halting gate (decides after each loop whether to stop early!)
        self.halt_head = nn.Sequential(
            nn.Linear(c.d_model, 128),
            nn.SiLU(),
            nn.Linear(128, 1),
        )

        # Nut 4: Direct Browser Output Heads
        self.action_head = nn.Sequential(
            nn.Linear(c.d_model, c.d_model // 2),
            nn.SiLU(),
            nn.Linear(c.d_model // 2, c.n_actions),
        )
        self.pointer_head = ElementPointerHead(c.d_model)
        self.critic_head = nn.Sequential(
            nn.Linear(c.d_model, 256),
            nn.SiLU(),
            nn.Linear(256, 2),  # [progress_logit, uncertainty_logit]
        )

        # Tied on-demand micro-text writer projection (only runs when action is `type` or `done`!)
        self.lm_down = nn.Linear(c.d_model, c.embed_dim, bias=False)

        cos, sin = precompute_rope(c.d_model // c.n_heads, c.max_seq_len, c.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def param_breakdown(self) -> Dict[str, int]:
        def cnt(mod: nn.Module) -> int:
            return sum(p.numel() for p in mod.parameters())
        bd = {
            "word_table_factorized": cnt(self.tok_emb) + cnt(self.emb_up) + cnt(self.lm_down),
            "stage1_prelude_4L": cnt(self.prelude),
            "stage2_looped_core_8L": cnt(self.core),
            "loop_adapters": cnt(self.loop_adapters) + cnt(self.halt_head),
            "stage3_coda_3L": cnt(self.coda) + cnt(self.final_norm),
            "heads_action_ptr_critic": cnt(self.action_head) + cnt(self.pointer_head) + cnt(self.critic_head),
        }
        bd["total_params"] = sum(p.numel() for p in self.parameters())
        bd["est_q4_mb"] = round(bd["total_params"] * 4.5 / 8.0 / (1024 * 1024), 1)
        return bd

    def _run_coda_and_heads(
        self,
        h: torch.Tensor,
        dec_pos: torch.Tensor,
        el_positions: torch.Tensor,
        el_valid_mask: torch.Tensor,
        attn_mask: Optional[torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        for blk in self.coda:
            h = blk(h, self.rope_cos, self.rope_sin, is_causal=False, attn_mask=attn_mask)
        h_out = self.final_norm(h)
        b = h_out.shape[0]
        h_dec = h_out[torch.arange(b, device=h_out.device), dec_pos]
        action_logits = self.action_head(h_dec)
        pointer_logits = self.pointer_head(h_dec, h_out, el_positions, el_valid_mask)
        critic_raw = self.critic_head(h_dec)
        return {
            "h_out": h_out,
            "h_dec": h_dec,
            "action_logits": action_logits,
            "pointer_logits": pointer_logits,
            "progress": torch.sigmoid(critic_raw[:, 0]),
            "uncertainty": torch.sigmoid(critic_raw[:, 1]),
        }

    def forward_decide(
        self,
        input_ids: torch.Tensor,          # [B, T]
        dec_pos: torch.Tensor,            # [B]
        el_positions: torch.Tensor,       # [B, M]
        el_valid_mask: torch.Tensor,      # [B, M]
        pad_mask: Optional[torch.Tensor] = None,  # [B, T] bool True=valid
        n_loops: Optional[int] = None,    # Force exact loops (1..max_loops); None = adaptive halt!
        halt_threshold: float = 0.80,
        return_all_loops: bool = False,   # True during deep-supervision training
    ) -> Dict[str, object]:
        """Single-pass bidirectional Page-Card decision with adaptive looped depth."""
        attn_mask = None
        if pad_mask is not None:
            # Broadcast [B, 1, 1, T] additive mask for SDPA
            attn_mask = pad_mask[:, None, None, :]

        # Stage 1: Fast Page Reader Prelude (runs ONCE)
        h0 = self.emb_up(self.tok_emb(input_ids))
        for blk in self.prelude:
            h0 = blk(h0, self.rope_cos, self.rope_sin, is_causal=False, attn_mask=attn_mask)

        # Stage 2: Adaptive Looped Reasoning Core (1..max_loops passes)
        h = h0
        b = h.shape[0]
        max_l = self.cfg.max_loops if n_loops is None else min(max(1, n_loops), self.cfg.max_loops)
        loop_outputs: List[Dict[str, torch.Tensor]] = []
        halt_probs: List[torch.Tensor] = []
        loops_run = 0

        for l_idx in range(max_l):
            h = self.loop_adapters[l_idx](h, h0)
            for blk in self.core:
                h = blk(h, self.rope_cos, self.rope_sin, is_causal=False, attn_mask=attn_mask)
            loops_run = l_idx + 1

            h_dec_l = h[torch.arange(b, device=h.device), dec_pos]
            hp = torch.sigmoid(self.halt_head(h_dec_l).squeeze(-1))
            halt_probs.append(hp)

            if return_all_loops:
                loop_outputs.append(self._run_coda_and_heads(h, dec_pos, el_positions, el_valid_mask, attn_mask))
            elif n_loops is None and b == 1 and float(hp.item()) >= halt_threshold:
                break

        if return_all_loops:
            final = loop_outputs[-1]
        else:
            final = self._run_coda_and_heads(h, dec_pos, el_positions, el_valid_mask, attn_mask)

        return {
            **final,
            "loops_run": loops_run,
            "effective_layers": self.cfg.n_prelude + loops_run * self.cfg.n_core + self.cfg.n_coda,
            "halt_probs": torch.stack(halt_probs, dim=1),  # [B, loops_run]
            "all_loop_outputs": loop_outputs if return_all_loops else None,
        }

    def forward_write_logits(self, seq_ids: torch.Tensor, n_loops: int = 1) -> torch.Tensor:
        """On-demand causal text writer (ONLY called when action is `type` or `done`)."""
        h0 = self.emb_up(self.tok_emb(seq_ids))
        for blk in self.prelude:
            h0 = blk(h0, self.rope_cos, self.rope_sin, is_causal=True)
        h = h0
        for l_idx in range(min(n_loops, self.cfg.max_loops)):
            h = self.loop_adapters[l_idx](h, h0)
            for blk in self.core:
                h = blk(h, self.rope_cos, self.rope_sin, is_causal=True)
        for blk in self.coda:
            h = blk(h, self.rope_cos, self.rope_sin, is_causal=True)
        h = self.final_norm(h)
        # Tied factorized LM head: [B, T, E] @ [E, V]
        return F.linear(self.lm_down(h), self.tok_emb.weight)
