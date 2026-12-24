"""BrowserBrain-v3: Unified Frontier On-Device Looped Direct-Pointer Architecture.

Combines 2025-2026 tiny reasoning & looped-transformer breakthroughs into ONE ultra-compact
on-device model (~180-315 MB at AVX-512 W4-G32/G64, replacing BOTH v2 brains!):

1. **Backbone-Agnostic Pure-PyTorch Core (zero `transformers` dependency):**
   Warm-starts bit-for-bit from modern open Apache-2.0 small reasoning backbones via
   direct `safetensors` loading:
   - `qwen3_06b`   (`Qwen/Qwen3-0.6B`, 596.0M unique params, 28L, QK-RMSNorm, hd=128)
   - `qwen25_05b`  (`Qwen/Qwen2.5-0.5B-Instruct`, 494.0M unique params, 24L, 2 KV heads, QKV bias)
   - `smollm2_360m` (`HuggingFaceTB/SmolLM2-360M-Instruct`, 361.8M unique params, 32L, Llama)
   - `smollm2_135m` (`HuggingFaceTB/SmolLM2-135M-Instruct`, 134.5M unique params, 30L, Llama)

2. **Decoupled Prelude - Shared Looped Core - Coda (Ouro / Huginn + STRM + Loop-LoRA):**
   - Channel-wise STRM input-anchor gating preserves `h_0` across loops `r = 2..R`.
   - Zero-initialized rank-16 Loop-LoRA + Mid-Core FiLM ensures Pass 1 starts bit-for-bit
     identical to pretrained weights while deeper loops specialize cleanly.
   - Optional Coconut-style Continuous Latent Thought Registers (`n_latent_thoughts`) sit
     right after `DECIDE:` and loop every pass as persistent vector working memory.

3. **True Token-Selective Mixture-of-Recursions (MoR, NeurIPS 2025):**
   - Pass 1 runs over the full context (minus cached static prefix) and caches `(K_1, V_1)`.
   - Loops `2..R` select ONLY the `mor_keep_ratio` (~25-35%) hardest tokens via a learned
     per-loop router PLUS all mandatory structural anchors (`apps`, `controls`, `latent thoughts`,
     `DECIDE`).
   - Only active tokens run Q/K/V/O + SwiGLU MLP (~3-4x less inner-loop compute!), while
     attending causally to ALL tokens (fresh active KV scatter-updated into full Pass-1 KV)
     at exact original RoPE positions — 100% exact train-test parity!

4. **Lossless Cross-Turn Persistent Prefix KV-Cache:**
   - Caches Prelude + Pass-1 Core + Pass-1 Coda KV on the immutable `USER_GOAL + AVAILABLE_APPS`
     prefix once per episode and reuses it across turns 2..N with zero numerical drift!

5. **Unified Direct-Pointer & Action Heads + Shared-KV LPT Micro-Writer:**
   - `op_head` (8-way): `CLICK | TYPE | SELECT | SCROLL | SWITCH_APP | CALC | ASK_USER | FINAL_ANSWER`
   - `ctrl_pointer` (bilinear Q-K + salience): points directly to `#0..#M-1` screen controls!
   - `app_pointer` (bilinear Q-K + salience): points directly to `@0..@A-1` available apps!
   - `scroll_dir_head`, `save_note_head`, `halt_head`, `critic_head` (`[progress, uncertainty]`).
   - Shared-KV LPT Micro-Writer + Option-Trie Constrained Short-Circuit Decoding (`SELECT`) +
     Shortlist Decoding (`TYPE`).
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file as load_safetensors
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from research.browser150m.model_v3.v3_encoder import (
    PRESET_HF_REPOS,
    V3_OPS,
    V3_OP_TO_ID,
    encode_v3_step_dict,
    get_v3_special_ids,
)


@dataclass
class BrowserBrainV3Config:
    preset: str = "qwen3_06b"
    hf_repo: str = "Qwen/Qwen3-0.6B"
    vocab_size: int = 151936
    d_model: int = 1024
    intermediate_size: int = 3072
    n_layers: int = 28
    n_heads: int = 16
    n_kv_heads: int = 8
    head_dim: int = 128
    attn_bias: bool = False
    qk_norm: bool = True
    rope_theta: float = 1000000.0
    rms_norm_eps: float = 1e-6
    max_seq_len: int = 1536
    # Prelude [0, core_start) | Shared Looped Core [core_start, core_end) x R | Coda [core_end, n_layers)
    core_start: int = 4
    core_end: int = 24
    max_loops: int = 4
    loop_adapter_rank: int = 16
    # Mixture-of-Recursions (MoR) token-selective looping (1.0 = full dense loops)
    mor_keep_ratio: float = 0.30
    mor_min_tokens: int = 24
    # Coconut-style continuous latent thought registers right after DECIDE:
    n_latent_thoughts: int = 2
    n_ops: int = 8

    @classmethod
    def from_preset(cls, preset: str, **overrides: Any) -> "BrowserBrainV3Config":
        key = preset.lower().strip()
        presets: Dict[str, Dict[str, Any]] = {
            "smollm2_135m": dict(
                preset="smollm2_135m",
                hf_repo=PRESET_HF_REPOS["smollm2_135m"],
                vocab_size=49152,
                d_model=576,
                intermediate_size=1536,
                n_layers=30,
                n_heads=9,
                n_kv_heads=3,
                head_dim=64,
                attn_bias=False,
                qk_norm=False,
                rope_theta=100000.0,
                rms_norm_eps=1e-5,
                core_start=4,
                core_end=26,
            ),
            "smollm2_360m": dict(
                preset="smollm2_360m",
                hf_repo=PRESET_HF_REPOS["smollm2_360m"],
                vocab_size=49152,
                d_model=960,
                intermediate_size=2560,
                n_layers=32,
                n_heads=15,
                n_kv_heads=5,
                head_dim=64,
                attn_bias=False,
                qk_norm=False,
                rope_theta=100000.0,
                rms_norm_eps=1e-5,
                core_start=4,
                core_end=28,
            ),
            "qwen25_05b": dict(
                preset="qwen25_05b",
                hf_repo=PRESET_HF_REPOS["qwen25_05b"],
                vocab_size=151936,
                d_model=896,
                intermediate_size=4864,
                n_layers=24,
                n_heads=14,
                n_kv_heads=2,
                head_dim=64,
                attn_bias=True,
                qk_norm=False,
                rope_theta=1000000.0,
                rms_norm_eps=1e-6,
                core_start=3,
                core_end=21,
            ),
            "qwen3_06b": dict(
                preset="qwen3_06b",
                hf_repo=PRESET_HF_REPOS["qwen3_06b"],
                vocab_size=151936,
                d_model=1024,
                intermediate_size=3072,
                n_layers=28,
                n_heads=16,
                n_kv_heads=8,
                head_dim=128,
                attn_bias=False,
                qk_norm=True,
                rope_theta=1000000.0,
                rms_norm_eps=1e-6,
                core_start=4,
                core_end=24,
            ),
        }
        if key not in presets:
            raise ValueError(f"Unknown preset {preset!r}. Choose from: {sorted(presets.keys())}")
        kw = dict(presets[key])
        kw.update(overrides)
        return cls(**kw)


class V3RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        var = x.float().pow(2).mean(-1, keepdim=True)
        return (x.float() * torch.rsqrt(var + self.eps)).to(x.dtype) * self.weight


def build_rope_cache(head_dim: int, max_seq_len: int, theta: float) -> Tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    t = torch.arange(max_seq_len, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos(), emb.sin()


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_rope_contiguous(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, pos_offset: int = 0) -> torch.Tensor:
    # x: [B, H, T, Dh]
    t = x.shape[2]
    c = cos[pos_offset : pos_offset + t].unsqueeze(0).unsqueeze(0).to(x.dtype)
    s = sin[pos_offset : pos_offset + t].unsqueeze(0).unsqueeze(0).to(x.dtype)
    return (x * c) + (_rotate_half(x) * s)


def apply_rope_indexed(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, pos_ids: torch.Tensor) -> torch.Tensor:
    # x: [B, H, S, Dh], pos_ids: [B, S]
    c = cos[pos_ids].unsqueeze(1).to(x.dtype)
    s = sin[pos_ids].unsqueeze(1).to(x.dtype)
    return (x * c) + (_rotate_half(x) * s)


def _sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    n_rep: int,
    attn_mask: Optional[torch.Tensor] = None,
    is_causal: bool = False,
) -> torch.Tensor:
    if n_rep > 1:
        try:
            return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=is_causal, enable_gqa=True)
        except TypeError:
            k_e = k.repeat_interleave(n_rep, dim=1)
            v_e = v.repeat_interleave(n_rep, dim=1)
            return F.scaled_dot_product_attention(q, k_e, v_e, attn_mask=attn_mask, is_causal=is_causal)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=is_causal)


class V3Attention(nn.Module):
    """Unified GQA Attention supporting SmolLM2, Qwen2.5 (QKV bias), and Qwen3 (QK-RMSNorm + explicit head_dim)."""

    def __init__(self, cfg: BrowserBrainV3Config) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.n_rep = self.n_heads // self.n_kv_heads
        self.q_dim = self.n_heads * self.head_dim
        self.kv_dim = self.n_kv_heads * self.head_dim
        self.use_qk_norm = bool(cfg.qk_norm)

        self.q_proj = nn.Linear(cfg.d_model, self.q_dim, bias=cfg.attn_bias)
        self.k_proj = nn.Linear(cfg.d_model, self.kv_dim, bias=cfg.attn_bias)
        self.v_proj = nn.Linear(cfg.d_model, self.kv_dim, bias=cfg.attn_bias)
        self.o_proj = nn.Linear(self.q_dim, cfg.d_model, bias=False)

        if self.use_qk_norm:
            self.q_norm = V3RMSNorm(self.head_dim, cfg.rms_norm_eps)
            self.k_norm = V3RMSNorm(self.head_dim, cfg.rms_norm_eps)
        else:
            self.q_norm = None
            self.k_norm = None

    def _project_qkv(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, t, _ = x.shape
        q = self.q_proj(x).view(b, t, self.n_heads, self.head_dim)
        k = self.k_proj(x).view(b, t, self.n_kv_heads, self.head_dim)
        v = self.v_proj(x).view(b, t, self.n_kv_heads, self.head_dim)
        if self.use_qk_norm and self.q_norm is not None and self.k_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)
        return q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        is_causal: bool = True,
        attn_mask: Optional[torch.Tensor] = None,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor, int]] = None,
        pos_offset: int = 0,
        clone_prefix_kv: bool = False,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, int]]:
        b, t, _ = x.shape
        q, k, v = self._project_qkv(x)
        q = apply_rope_contiguous(q, cos, sin, pos_offset=pos_offset)
        k = apply_rope_contiguous(k, cos, sin, pos_offset=pos_offset)

        if kv_cache is not None:
            k_buf, v_buf, cur_len = kv_cache
            if (not clone_prefix_kv) and (cur_len + t <= k_buf.shape[2]):
                k_buf[:, :, cur_len : cur_len + t, :] = k
                v_buf[:, :, cur_len : cur_len + t, :] = v
                k_use = k_buf[:, :, : cur_len + t, :]
                v_use = v_buf[:, :, : cur_len + t, :]
                new_kv = (k_buf, v_buf, cur_len + t)
            else:
                k_use = torch.cat([k_buf[:, :, :cur_len, :], k], dim=2)
                v_use = torch.cat([v_buf[:, :, :cur_len, :], v], dim=2)
                new_kv = (k_use, v_use, k_use.shape[2])
        else:
            k_use, v_use = k, v
            new_kv = (k_use, v_use, k_use.shape[2])

        use_causal = is_causal and (kv_cache is None) and (attn_mask is None) and (t > 1)
        eff_mask = attn_mask
        if is_causal and (kv_cache is not None) and (attn_mask is None) and (t > 1):
            k_len = k_use.shape[2]
            past_len = k_len - t
            q_idx = torch.arange(past_len, k_len, device=x.device).unsqueeze(1)
            k_idx = torch.arange(k_len, device=x.device).unsqueeze(0)
            eff_mask = (k_idx <= q_idx).unsqueeze(0).unsqueeze(0)

        out = _sdpa(q, k_use, v_use, n_rep=self.n_rep, attn_mask=eff_mask, is_causal=use_causal)
        out = out.transpose(1, 2).contiguous().view(b, t, self.q_dim)
        return self.o_proj(out), new_kv

    def forward_sparse_active(
        self,
        x_act: torch.Tensor,            # [B, S_act, D]
        active_pos: torch.Tensor,       # [B, S_act] sorted original positions
        k_full: torch.Tensor,           # [B, H_kv, T, Dh]
        v_full: torch.Tensor,           # [B, H_kv, T, Dh]
        sparse_causal_mask: torch.Tensor,  # [B, 1, S_act, T] bool
        cos: torch.Tensor,
        sin: torch.Tensor,
        inplace_kv: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """MoR Sparse-Active Attention: compute Q/K/V/O ONLY on active tokens, attend to ALL T tokens!"""
        b, s_act, _ = x_act.shape
        q_act, k_act, v_act = self._project_qkv(x_act)
        q_act = apply_rope_indexed(q_act, cos, sin, active_pos)
        k_act = apply_rope_indexed(k_act, cos, sin, active_pos)

        idx_kv = active_pos[:, None, :, None].expand(b, self.n_kv_heads, s_act, self.head_dim)
        if inplace_kv:
            k_full.scatter_(2, idx_kv, k_act)
            v_full.scatter_(2, idx_kv, v_act)
            k_upd, v_upd = k_full, v_full
        else:
            k_upd = k_full.scatter(2, idx_kv, k_act)
            v_upd = v_full.scatter(2, idx_kv, v_act)

        out = _sdpa(q_act, k_upd, v_upd, n_rep=self.n_rep, attn_mask=sparse_causal_mask, is_causal=False)
        out = out.transpose(1, 2).contiguous().view(b, s_act, self.q_dim)
        return self.o_proj(out), k_upd, v_upd


class V3MLP(nn.Module):
    def __init__(self, cfg: BrowserBrainV3Config) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(cfg.d_model, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.d_model, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class V3Layer(nn.Module):
    def __init__(self, cfg: BrowserBrainV3Config) -> None:
        super().__init__()
        self.input_layernorm = V3RMSNorm(cfg.d_model, cfg.rms_norm_eps)
        self.self_attn = V3Attention(cfg)
        self.post_attention_layernorm = V3RMSNorm(cfg.d_model, cfg.rms_norm_eps)
        self.mlp = V3MLP(cfg)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        is_causal: bool = True,
        attn_mask: Optional[torch.Tensor] = None,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor, int]] = None,
        pos_offset: int = 0,
        clone_prefix_kv: bool = False,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, int]]:
        a, new_kv = self.self_attn(
            self.input_layernorm(x),
            cos,
            sin,
            is_causal=is_causal,
            attn_mask=attn_mask,
            kv_cache=kv_cache,
            pos_offset=pos_offset,
            clone_prefix_kv=clone_prefix_kv,
        )
        x = x + a
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x, new_kv

    def forward_sparse_active(
        self,
        x_act: torch.Tensor,
        active_pos: torch.Tensor,
        k_full: torch.Tensor,
        v_full: torch.Tensor,
        sparse_causal_mask: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        inplace_kv: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        a, k_upd, v_upd = self.self_attn.forward_sparse_active(
            self.input_layernorm(x_act),
            active_pos,
            k_full,
            v_full,
            sparse_causal_mask,
            cos,
            sin,
            inplace_kv=inplace_kv,
        )
        x_act = x_act + a
        x_act = x_act + self.mlp(self.post_attention_layernorm(x_act))
        return x_act, k_upd, v_upd


class STRMAnchorGateV3(nn.Module):
    """Channel-wise gated input-anchor mixing + zero-init rank-r Loop-LoRA for loop r >= 2."""

    def __init__(self, d_model: int, rank: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.norm_h = V3RMSNorm(d_model, eps)
        self.norm_0 = V3RMSNorm(d_model, eps)
        self.gate_proj = nn.Linear(d_model * 2, d_model, bias=True)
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
        return mixed + self.step_emb + self.up(F.silu(self.down(hn)))


class MidCoreSpecializerV3(nn.Module):
    """Zero-init FiLM scale + rank-r residual adapter applied inside the shared core on loop r >= 2."""

    def __init__(self, d_model: int, rank: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.norm = V3RMSNorm(d_model, eps)
        self.film_scale = nn.Parameter(torch.zeros(1, 1, d_model))
        self.down = nn.Linear(d_model, rank, bias=False)
        self.up = nn.Linear(rank, d_model, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        hn = self.norm(h)
        return h * (1.0 + self.film_scale) + self.up(F.silu(self.down(hn)))


class MoRTokenRouter(nn.Module):
    """Lightweight Mixture-of-Recursions token importance router for loop r >= 2."""

    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.norm = V3RMSNorm(d_model, eps)
        self.proj = nn.Linear(d_model, 1, bias=True)
        nn.init.zeros_(self.proj.weight)
        nn.init.constant_(self.proj.bias, 2.0)  # sigmoid(+2.0) ~= 0.88 at Step 0

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.proj(self.norm(h)).squeeze(-1)  # [B, T]


@dataclass
class PrefixKVCache:
    """Lossless Cross-Turn Persistent Prefix KV-Cache for immutable `USER_GOAL + AVAILABLE_APPS`."""
    prefix_hash: str
    prefix_len: int
    prelude_kv: List[Tuple[torch.Tensor, torch.Tensor, int]]
    core_p1_kv: List[Tuple[torch.Tensor, torch.Tensor, int]]
    coda_p1_kv: List[Tuple[torch.Tensor, torch.Tensor, int]]
    h_prelude_prefix: torch.Tensor
    h_core_p1_prefix: torch.Tensor
    h_coda_p1_prefix: torch.Tensor


class BrowserBrainV3(nn.Module):
    """Unified Looped Direct-Pointer Agent Core with MoR + Cross-Turn Prefix KV + Shared-KV Writer."""

    def __init__(self, cfg: Optional[BrowserBrainV3Config] = None) -> None:
        super().__init__()
        self.cfg = cfg or BrowserBrainV3Config.from_preset("qwen3_06b")
        c = self.cfg

        # Pretrained-compatible backbone (exact SmolLM2 / Qwen2.5 / Qwen3 key layout!)
        self.embed_tokens = nn.Embedding(c.vocab_size, c.d_model)
        self.layers = nn.ModuleList([V3Layer(c) for _ in range(c.n_layers)])
        self.norm = V3RMSNorm(c.d_model, c.rms_norm_eps)

        # Coconut-style Continuous Latent Thought Registers (placed right after DECIDE:)
        if c.n_latent_thoughts > 0:
            self.latent_thought_embs = nn.Parameter(torch.zeros(c.n_latent_thoughts, c.d_model))
            nn.init.normal_(self.latent_thought_embs, mean=0.0, std=0.02)
        else:
            self.register_parameter("latent_thought_embs", None)

        # Looped Core Recurrence + Mixture-of-Recursions Routers (loops 2..max_loops)
        n_extra = max(0, c.max_loops - 1)
        self.entry_gates = nn.ModuleList([
            STRMAnchorGateV3(c.d_model, c.loop_adapter_rank, c.rms_norm_eps) for _ in range(n_extra)
        ])
        self.mid_specializers = nn.ModuleList([
            MidCoreSpecializerV3(c.d_model, c.loop_adapter_rank, c.rms_norm_eps) for _ in range(n_extra)
        ])
        self.mor_routers = nn.ModuleList([
            MoRTokenRouter(c.d_model, c.rms_norm_eps) for _ in range(n_extra)
        ])
        self.core_mid = c.core_start + (c.core_end - c.core_start) // 2

        # Unified Direct-Pointer & Action Heads
        self.op_head = nn.Sequential(
            nn.Linear(c.d_model, c.d_model),
            nn.SiLU(),
            nn.Linear(c.d_model, c.n_ops),
        )
        # Direct Control Pointer Head (#0..#M-1)
        self.ctrl_q = nn.Linear(c.d_model, c.d_model, bias=False)
        self.ctrl_k = nn.Linear(c.d_model, c.d_model, bias=False)
        self.ctrl_bias = nn.Linear(c.d_model, 1)

        # Direct App Pointer Head (@0..@A-1)
        self.app_q = nn.Linear(c.d_model, c.d_model, bias=False)
        self.app_k = nn.Linear(c.d_model, c.d_model, bias=False)
        self.app_bias = nn.Linear(c.d_model, 1)

        # Auxiliary heads (zero-decode scroll dir, scratchpad save_note, adaptive halt, critic)
        self.scroll_dir_head = nn.Sequential(nn.Linear(c.d_model, 128), nn.SiLU(), nn.Linear(128, 2))
        self.save_note_head = nn.Sequential(nn.Linear(c.d_model, 128), nn.SiLU(), nn.Linear(128, 1))
        self.halt_head = nn.Sequential(nn.Linear(c.d_model, 128), nn.SiLU(), nn.Linear(128, 1))
        self.critic_head = nn.Sequential(nn.Linear(c.d_model, 192), nn.SiLU(), nn.Linear(192, 2))

        cos, sin = build_rope_cache(c.head_dim, c.max_seq_len, c.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        # Runtime persistent task prefix cache (for `act_step` + `reset_task_cache`)
        self._task_prefix_cache: Optional[PrefixKVCache] = None

    def reset_task_cache(self) -> None:
        """Clear Cross-Turn Persistent Prefix KV-Cache (call on task reset or resume after ASK_USER)."""
        self._task_prefix_cache = None

    def load_pretrained_state_dict(self, state_dict: Dict[str, torch.Tensor]) -> Tuple[int, int, int]:
        """Load HuggingFace SmolLM2 / Qwen2.5 / Qwen3 weights bit-for-bit into backbone."""
        mapped: Dict[str, torch.Tensor] = {}
        for k, v in state_dict.items():
            nk = k[6:] if k.startswith("model.") else k
            if nk == "lm_head.weight":
                continue  # Tied to embed_tokens.weight!
            mapped[nk] = v
        missing, unexpected = self.load_state_dict(mapped, strict=False)
        # Initialize Coconut latent thought slots around actual embedding distribution for smooth Step 0!
        if self.latent_thought_embs is not None and "embed_tokens.weight" in mapped:
            with torch.no_grad():
                emb_w = mapped["embed_tokens.weight"].float()
                mean_vec = emb_w[: min(4096, emb_w.shape[0])].mean(dim=0)
                std_val = float(emb_w[: min(4096, emb_w.shape[0])].std().item()) * 0.15
                gen = torch.Generator().manual_seed(1337)
                noise = torch.randn(self.latent_thought_embs.shape, generator=gen) * std_val
                self.latent_thought_embs.copy_((mean_vec.unsqueeze(0) + noise).to(self.latent_thought_embs.dtype))
        loaded = len(mapped) - len(unexpected)
        return loaded, len(missing), len(unexpected)

    def load_pretrained_hf(self, cache_root: str = "research/browser150m/models") -> Tuple[int, int, int]:
        """Download (if not cached) and load pretrained HF safetensors for `self.cfg.hf_repo`."""
        repo = self.cfg.hf_repo
        if repo == "HuggingFaceTB/SmolLM2-135M-Instruct" and (Path(cache_root) / "smollm2_135m" / "model.safetensors").is_file():
            local_dir = Path(cache_root) / "smollm2_135m"
        else:
            local_dir = Path(cache_root) / repo.replace("/", "__").lower()
            local_dir.mkdir(parents=True, exist_ok=True)
        single = local_dir / "model.safetensors"
        if not single.is_file():
            try:
                hf_hub_download(repo_id=repo, filename="model.safetensors", local_dir=str(local_dir))
            except Exception:
                # Support sharded safetensors fallback
                idx_p = hf_hub_download(repo_id=repo, filename="model.safetensors.index.json", local_dir=str(local_dir))
                idx = json.load(open(idx_p))
                shard_files = sorted(set(idx["weight_map"].values()))
                st: Dict[str, torch.Tensor] = {}
                for sf in shard_files:
                    sp = hf_hub_download(repo_id=repo, filename=sf, local_dir=str(local_dir))
                    st.update(load_safetensors(sp))
                return self.load_pretrained_state_dict(st)
        return self.load_pretrained_state_dict(load_safetensors(str(single)))

    def param_summary(self) -> Dict[str, Any]:
        total = sum(p.numel() for p in self.parameters())
        emb = sum(p.numel() for p in self.embed_tokens.parameters())
        body = sum(p.numel() for p in self.layers.parameters()) + sum(p.numel() for p in self.norm.parameters())
        v3_extra = total - emb - body
        c = self.cfg
        core_len = c.core_end - c.core_start
        return {
            "preset": c.preset,
            "hf_repo": c.hf_repo,
            "embed_params": emb,
            "backbone_body_params": body,
            "v3_loop_mor_pointer_params": v3_extra,
            "total_params": total,
            "max_loops": c.max_loops,
            "mor_keep_ratio": c.mor_keep_ratio,
            "n_latent_thoughts": c.n_latent_thoughts,
            "core_layers": f"{c.core_start}..{c.core_end - 1} ({core_len}L)",
            "effective_layers_range": f"{c.n_layers} -> {c.n_layers + (c.max_loops - 1) * core_len}",
            "est_w8pc_mb": round(total * 1.005 / (1024 * 1024), 1),
            "est_w4g32_mb": round((body * 0.5625 + emb * 0.53125 + v3_extra * 1.02) / (1024 * 1024), 1),
            "est_w4g64_mb": round((body * 0.53125 + emb * 0.53125 + v3_extra * 1.02) / (1024 * 1024), 1),
        }

    def _inject_latent_thoughts(
        self,
        h: torch.Tensor,
        latent_positions: Optional[torch.Tensor],  # [B, K_lat] global positions
        pos_offset: int = 0,
    ) -> torch.Tensor:
        if self.latent_thought_embs is None or latent_positions is None or latent_positions.shape[1] == 0:
            return h
        b, t_cur, d = h.shape
        k_lat = min(latent_positions.shape[1], self.latent_thought_embs.shape[0])
        rel_pos = latent_positions[:, :k_lat] - pos_offset  # [B, K_lat]
        valid = (rel_pos >= 0) & (rel_pos < t_cur)
        if not valid.any():
            return h
        # Clone once so scatter/index_put is autograd-safe!
        h = h.clone()
        b_idx = torch.arange(b, device=h.device)
        for k in range(k_lat):
            mask_k = valid[:, k]
            if mask_k.any():
                h[b_idx[mask_k], rel_pos[mask_k, k]] = self.latent_thought_embs[k].to(h.dtype)
        return h

    def _score_heads_from_states(
        self,
        h_full: torch.Tensor,              # [B, T, D]
        dec_pos: torch.Tensor,             # [B]
        ctrl_positions: torch.Tensor,      # [B, M]
        ctrl_valid_mask: torch.Tensor,     # [B, M] bool
        app_positions: torch.Tensor,       # [B, A]
        app_valid_mask: torch.Tensor,      # [B, A] bool
    ) -> Dict[str, torch.Tensor]:
        b, t, d = h_full.shape
        b_idx = torch.arange(b, device=h_full.device)
        h_dec = self.norm(h_full[b_idx, dec_pos.clamp(0, t - 1)])  # [B, D]

        m = ctrl_positions.shape[1]
        c_idx = ctrl_positions.clamp(0, t - 1).unsqueeze(-1).expand(b, m, d)
        h_ctrl = self.norm(torch.gather(h_full, 1, c_idx))  # [B, M, D]

        a = app_positions.shape[1]
        a_idx = app_positions.clamp(0, t - 1).unsqueeze(-1).expand(b, a, d)
        h_app = self.norm(torch.gather(h_full, 1, a_idx))  # [B, A, D]

        inv_sqrt_d = 1.0 / math.sqrt(d)
        op_logits = self.op_head(h_dec)

        cq = self.ctrl_q(h_dec).unsqueeze(1)
        ck = self.ctrl_k(h_ctrl)
        ctrl_logits = (cq * ck).sum(dim=-1) * inv_sqrt_d + self.ctrl_bias(h_ctrl).squeeze(-1)
        ctrl_logits = ctrl_logits.masked_fill(~ctrl_valid_mask, -1e9)

        aq = self.app_q(h_dec).unsqueeze(1)
        ak = self.app_k(h_app)
        app_logits = (aq * ak).sum(dim=-1) * inv_sqrt_d + self.app_bias(h_app).squeeze(-1)
        app_logits = app_logits.masked_fill(~app_valid_mask, -1e9)

        scroll_dir_logits = self.scroll_dir_head(h_dec)
        save_note_logit = self.save_note_head(h_dec).squeeze(-1)
        halt_logit = self.halt_head(h_dec).squeeze(-1)
        crit = self.critic_head(h_dec)

        return {
            "op_logits": op_logits,
            "ctrl_logits": ctrl_logits,
            "app_logits": app_logits,
            "scroll_dir_logits": scroll_dir_logits,
            "save_note_logit": save_note_logit,
            "halt_logit": halt_logit,
            "halt_prob": torch.sigmoid(halt_logit),
            "progress": torch.sigmoid(crit[:, 0]),
            "uncertainty": torch.sigmoid(crit[:, 1]),
            "h_dec_norm": h_dec,
        }

    def _run_dense_range(
        self,
        h: torch.Tensor,
        start: int,
        end: int,
        need_kv: bool = False,
        prefix_kvs: Optional[List[Tuple[torch.Tensor, torch.Tensor, int]]] = None,
        pos_offset: int = 0,
        mid_spec: Optional[MidCoreSpecializerV3] = None,
        use_grad_checkpoint: bool = False,
    ) -> Tuple[torch.Tensor, List[Tuple[torch.Tensor, torch.Tensor, int]]]:
        kvs: List[Tuple[torch.Tensor, torch.Tensor, int]] = []
        for local_i, idx in enumerate(range(start, end)):
            if mid_spec is not None and idx == self.core_mid:
                h = mid_spec(h)
            layer = self.layers[idx]
            pkv = prefix_kvs[local_i] if prefix_kvs is not None else None
            if use_grad_checkpoint and self.training and (pkv is None):
                if need_kv:
                    def _fn_kv(x_in: torch.Tensor, _layer=layer) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                        ox, okv = _layer(x_in, self.rope_cos, self.rope_sin, is_causal=True, pos_offset=pos_offset)
                        return ox, okv[0], okv[1]
                    h, k_t, v_t = grad_checkpoint(_fn_kv, h, use_reentrant=False)
                    kvs.append((k_t, v_t, int(k_t.shape[2])))
                else:
                    def _fn(x_in: torch.Tensor, _layer=layer) -> torch.Tensor:
                        ox, _ = _layer(x_in, self.rope_cos, self.rope_sin, is_causal=True, pos_offset=pos_offset)
                        return ox
                    h = grad_checkpoint(_fn, h, use_reentrant=False)
            else:
                h, kv = layer(
                    h,
                    self.rope_cos,
                    self.rope_sin,
                    is_causal=True,
                    kv_cache=pkv,
                    pos_offset=pos_offset,
                    clone_prefix_kv=(pkv is not None),
                )
                if need_kv:
                    kvs.append(kv)
        return h, kvs

    def _select_mor_active(
        self,
        h_core: torch.Tensor,              # [B, T, D]
        loop_idx: int,
        seq_lens: torch.Tensor,            # [B]
        dec_pos: torch.Tensor,             # [B]
        ctrl_positions: torch.Tensor,      # [B, M]
        ctrl_valid_mask: torch.Tensor,     # [B, M]
        app_positions: torch.Tensor,       # [B, A]
        app_valid_mask: torch.Tensor,      # [B, A]
        latent_positions: Optional[torch.Tensor],  # [B, K_lat]
        keep_ratio: float,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Select ascending active positions `[B, S_act]` + soft router gates + mean non-mandatory prob."""
        b, t, _ = h_core.shape
        device = h_core.device
        router = self.mor_routers[loop_idx - 1]
        r_logits = router(h_core)  # [B, T]

        pos_arange = torch.arange(t, device=device).unsqueeze(0)
        valid_tok = pos_arange < seq_lens.unsqueeze(1)  # [B, T]
        mandatory = torch.zeros((b, t), dtype=torch.bool, device=device)

        b_idx = torch.arange(b, device=device)
        mandatory[b_idx, dec_pos.clamp(0, t - 1)] = True
        if latent_positions is not None and latent_positions.shape[1] > 0:
            mandatory.scatter_(1, latent_positions.clamp(0, t - 1), True)
        if app_positions.shape[1] > 0:
            mandatory.scatter_(1, app_positions.clamp(0, t - 1), app_valid_mask)
        if ctrl_positions.shape[1] > 0:
            mandatory.scatter_(1, ctrl_positions.clamp(0, t - 1), ctrl_valid_mask)
        mandatory = mandatory & valid_tok

        max_mand = int(mandatory.sum(dim=1).max().item())
        target_k = max(max_mand, self.cfg.mor_min_tokens, int(math.ceil(t * keep_ratio)))
        s_act = min(t, max(1, target_k))

        sel_scores = r_logits.masked_fill(~valid_tok, -1e9) + mandatory.float() * 1e6
        _, topk_idx = torch.topk(sel_scores, k=s_act, dim=1, largest=True, sorted=False)
        active_pos, _ = torch.sort(topk_idx, dim=1)  # [B, S_act] sorted ascending

        act_logits = torch.gather(r_logits, 1, active_pos)  # [B, S_act]
        act_gates = torch.sigmoid(act_logits)  # [B, S_act]

        non_mand = valid_tok & (~mandatory)
        if non_mand.any():
            mean_route_prob = torch.sigmoid(r_logits[non_mand]).mean()
        else:
            mean_route_prob = torch.tensor(keep_ratio, device=device, dtype=h_core.dtype)
        return active_pos, act_gates, mean_route_prob

    @torch.no_grad()
    def build_static_prefix_cache(self, prefix_ids: torch.Tensor, prefix_hash: str) -> PrefixKVCache:
        """Compute & cache Prelude + Pass-1 Core + Pass-1 Coda KV on immutable static prefix [1, P]."""
        c = self.cfg
        p_len = int(prefix_ids.shape[1])
        h = self.embed_tokens(prefix_ids)
        h_0, prelude_kv = self._run_dense_range(h, 0, c.core_start, need_kv=True)
        h_core, core_p1_kv = self._run_dense_range(h_0, c.core_start, c.core_end, need_kv=True)
        h_coda, coda_p1_kv = self._run_dense_range(h_core, c.core_end, c.n_layers, need_kv=True)
        return PrefixKVCache(
            prefix_hash=prefix_hash,
            prefix_len=p_len,
            prelude_kv=prelude_kv,
            core_p1_kv=core_p1_kv,
            coda_p1_kv=coda_p1_kv,
            h_prelude_prefix=h_0,
            h_core_p1_prefix=h_core,
            h_coda_p1_prefix=h_coda,
        )

    def forward_v3(
        self,
        input_ids: torch.Tensor,                        # [B, T] (full sequence even when prefix_cache is passed)
        dec_pos: torch.Tensor,                          # [B]
        ctrl_positions: torch.Tensor,                   # [B, M]
        ctrl_valid_mask: torch.Tensor,                  # [B, M] bool
        app_positions: torch.Tensor,                    # [B, A]
        app_valid_mask: torch.Tensor,                   # [B, A] bool
        latent_positions: Optional[torch.Tensor] = None,  # [B, K_lat]
        seq_lens: Optional[torch.Tensor] = None,        # [B] true lengths (default T)
        n_loops: Optional[int] = None,                  # None = adaptive halt (B=1 eval) or max_loops (train)
        halt_threshold: float = 0.85,
        mor_keep_ratio: Optional[float] = None,         # None = use cfg.mor_keep_ratio
        prefix_cache: Optional[PrefixKVCache] = None,   # Optional lossless Cross-Turn Prefix KV cache (B=1)
        return_all_loops: bool = False,
        return_kv: bool = False,
        use_grad_checkpoint: bool = False,
    ) -> Dict[str, Any]:
        """Run Prelude -> MoR Looped Core (1..R) -> Coda with optional Cross-Turn Prefix Cache & LPT KV."""
        c = self.cfg
        b, t = input_ids.shape
        device = input_ids.device
        if seq_lens is None:
            seq_lens = torch.full((b,), t, dtype=torch.long, device=device)

        max_l = c.max_loops if n_loops is None else min(max(1, int(n_loops)), c.max_loops)
        keep_ratio = c.mor_keep_ratio if mor_keep_ratio is None else float(mor_keep_ratio)
        use_mor = (max_l > 1) and (keep_ratio < 0.999)
        inplace_kv = (not self.training) and (not torch.is_grad_enabled())

        # Determine if Cross-Turn Persistent Prefix KV-Cache applies cleanly
        use_prefix_cache = (
            prefix_cache is not None
            and b == 1
            and prefix_cache.prefix_len > 0
            and prefix_cache.prefix_len < t
        )

        # =====================================================================
        # 1. PRELUDE [0 .. core_start)
        # =====================================================================
        if use_prefix_cache:
            assert prefix_cache is not None
            p = prefix_cache.prefix_len
            h_dyn = self.embed_tokens(input_ids[:, p:])
            h_dyn = self._inject_latent_thoughts(h_dyn, latent_positions, pos_offset=p)
            h_0_dyn, prelude_kvs = self._run_dense_range(
                h_dyn, 0, c.core_start, need_kv=return_kv, prefix_kvs=prefix_cache.prelude_kv, pos_offset=p
            )
            h_0 = torch.cat([prefix_cache.h_prelude_prefix, h_0_dyn], dim=1)
        else:
            h_emb = self.embed_tokens(input_ids)
            h_emb = self._inject_latent_thoughts(h_emb, latent_positions, pos_offset=0)
            h_0, prelude_kvs = self._run_dense_range(
                h_emb, 0, c.core_start, need_kv=return_kv, use_grad_checkpoint=use_grad_checkpoint
            )

        # =====================================================================
        # 2. PASS 1: CORE [core_start .. core_end) + optional CODA [core_end .. n_layers)
        # =====================================================================
        need_core_kv_p1 = use_mor or (return_kv and (max_l == 1 or (n_loops is None and b == 1)))
        if use_prefix_cache:
            assert prefix_cache is not None
            p = prefix_cache.prefix_len
            h_core_dyn, core_kvs = self._run_dense_range(
                h_0_dyn, c.core_start, c.core_end, need_kv=need_core_kv_p1,
                prefix_kvs=prefix_cache.core_p1_kv, pos_offset=p
            )
            h_core = torch.cat([prefix_cache.h_core_p1_prefix, h_core_dyn], dim=1)
        else:
            h_core, core_kvs = self._run_dense_range(
                h_0, c.core_start, c.core_end, need_kv=need_core_kv_p1,
                use_grad_checkpoint=use_grad_checkpoint,
            )

        # Pass 1 Coda is needed when: R=1, return_all_loops, adaptive halt, OR MoR needs Pass-1 Coda KV!
        need_coda_kv_p1 = use_mor or (return_kv and (max_l == 1 or (n_loops is None and b == 1)))
        need_score_p1 = return_all_loops or (max_l == 1) or (n_loops is None and b == 1)
        coda_kvs: List[Tuple[torch.Tensor, torch.Tensor, int]] = []
        h_coda = h_core
        all_outs: List[Dict[str, torch.Tensor]] = []
        mor_active_counts: List[int] = [t]
        mor_route_probs: List[torch.Tensor] = []
        loops_run = 1

        if need_coda_kv_p1 or need_score_p1:
            if use_prefix_cache:
                assert prefix_cache is not None
                p = prefix_cache.prefix_len
                h_coda_dyn, coda_kvs = self._run_dense_range(
                    h_core_dyn, c.core_end, c.n_layers, need_kv=need_coda_kv_p1,
                    prefix_kvs=prefix_cache.coda_p1_kv, pos_offset=p
                )
                h_coda = torch.cat([prefix_cache.h_coda_p1_prefix, h_coda_dyn], dim=1)
            else:
                h_coda, coda_kvs = self._run_dense_range(
                    h_core, c.core_end, c.n_layers, need_kv=need_coda_kv_p1,
                    use_grad_checkpoint=use_grad_checkpoint,
                )
            if need_score_p1:
                scores_1 = self._score_heads_from_states(
                    h_coda, dec_pos, ctrl_positions, ctrl_valid_mask, app_positions, app_valid_mask
                )
                all_outs.append(scores_1)

        early_halted = (
            max_l > 1
            and not return_all_loops
            and n_loops is None
            and not self.training
            and b == 1
            and bool(all_outs)
            and float(all_outs[-1]["halt_prob"].item()) >= halt_threshold
        )

        # =====================================================================
        # 3. LOOPS 2..R: DENSE OR TOKEN-SELECTIVE MIXTURE-OF-RECURSIONS (MoR)
        # =====================================================================
        if max_l > 1 and not early_halted:
            pos_k = torch.arange(t, device=device).view(1, 1, t)
            valid_k = pos_k < seq_lens.view(b, 1, 1)

            for loop_idx in range(1, max_l):
                is_last_planned = (loop_idx == max_l - 1)
                need_score_now = return_all_loops or is_last_planned or (n_loops is None and b == 1)
                need_kv_now = return_kv and (is_last_planned or (n_loops is None and b == 1))
                entry_gate = self.entry_gates[loop_idx - 1]
                mid_spec = self.mid_specializers[loop_idx - 1]

                if use_mor:
                    active_pos, act_gates, mean_rprob = self._select_mor_active(
                        h_core, loop_idx, seq_lens, dec_pos,
                        ctrl_positions, ctrl_valid_mask, app_positions, app_valid_mask,
                        latent_positions, keep_ratio=keep_ratio,
                    )
                    s_act = int(active_pos.shape[1])
                    mor_active_counts.append(s_act)
                    mor_route_probs.append(mean_rprob)

                    idx_d = active_pos.unsqueeze(-1).expand(b, s_act, c.d_model)
                    h_act_prev = torch.gather(h_core, 1, idx_d)
                    h0_act = torch.gather(h_0, 1, idx_d)
                    h_act = entry_gate(h_act_prev, h0_act)

                    # Exact causal mask for sparse active queries attending to all T keys!
                    sparse_mask = ((pos_k <= active_pos.unsqueeze(-1)) & valid_k).unsqueeze(1)  # [B, 1, S_act, T]

                    new_core_kvs: List[Tuple[torch.Tensor, torch.Tensor, int]] = []
                    for local_i, layer_idx in enumerate(range(c.core_start, c.core_end)):
                        if layer_idx == self.core_mid:
                            h_act = mid_spec(h_act)
                        layer = self.layers[layer_idx]
                        k_f, v_f, k_ln = core_kvs[local_i]
                        if use_grad_checkpoint and self.training:
                            def _sp_fn(
                                xa: torch.Tensor, kf: torch.Tensor, vf: torch.Tensor,
                                _layer=layer, _ap=active_pos, _sm=sparse_mask
                            ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                                return _layer.forward_sparse_active(
                                    xa, _ap, kf, vf, _sm, self.rope_cos, self.rope_sin, inplace_kv=False
                                )
                            h_act, k_u, v_u = grad_checkpoint(_sp_fn, h_act, k_f, v_f, use_reentrant=False)
                        else:
                            h_act, k_u, v_u = layer.forward_sparse_active(
                                h_act, active_pos, k_f, v_f, sparse_mask,
                                self.rope_cos, self.rope_sin, inplace_kv=inplace_kv
                            )
                        new_core_kvs.append((k_u, v_u, k_ln))
                    core_kvs = new_core_kvs

                    # Differentiable MoR residual gating (flows gradient straight to MoR router!)
                    h_act_out = h_act_prev + act_gates.unsqueeze(-1) * (h_act - h_act_prev)
                    if inplace_kv:
                        h_core.scatter_(1, idx_d, h_act_out)
                    else:
                        h_core = h_core.scatter(1, idx_d, h_act_out)

                    loops_run = loop_idx + 1
                    if need_score_now or need_kv_now:
                        h_coda_act = h_act_out
                        new_coda_kvs: List[Tuple[torch.Tensor, torch.Tensor, int]] = []
                        for local_i, layer_idx in enumerate(range(c.core_end, c.n_layers)):
                            layer = self.layers[layer_idx]
                            k_f, v_f, k_ln = coda_kvs[local_i]
                            if use_grad_checkpoint and self.training and not need_kv_now:
                                def _csp_fn(
                                    xa: torch.Tensor, kf: torch.Tensor, vf: torch.Tensor,
                                    _layer=layer, _ap=active_pos, _sm=sparse_mask
                                ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                                    return _layer.forward_sparse_active(
                                        xa, _ap, kf, vf, _sm, self.rope_cos, self.rope_sin, inplace_kv=False
                                    )
                                h_coda_act, k_u, v_u = grad_checkpoint(_csp_fn, h_coda_act, k_f, v_f, use_reentrant=False)
                            else:
                                h_coda_act, k_u, v_u = layer.forward_sparse_active(
                                    h_coda_act, active_pos, k_f, v_f, sparse_mask,
                                    self.rope_cos, self.rope_sin, inplace_kv=inplace_kv
                                )
                            new_coda_kvs.append((k_u, v_u, k_ln))
                        coda_kvs = new_coda_kvs

                        if inplace_kv:
                            h_coda.scatter_(1, idx_d, h_coda_act)
                        else:
                            h_coda = h_coda.scatter(1, idx_d, h_coda_act)

                        if need_score_now:
                            scores_l = self._score_heads_from_states(
                                h_coda, dec_pos, ctrl_positions, ctrl_valid_mask, app_positions, app_valid_mask
                            )
                            all_outs.append(scores_l)
                else:
                    # Dense full-sequence loop (`mor_keep_ratio == 1.0`, exact Ouro/Huginn control!)
                    mor_active_counts.append(t)
                    h_in = entry_gate(h_core, h_0)
                    h_core, core_kvs_cur = self._run_dense_range(
                        h_in, c.core_start, c.core_end, need_kv=need_kv_now,
                        mid_spec=mid_spec, use_grad_checkpoint=(use_grad_checkpoint and not need_kv_now)
                    )
                    if need_kv_now:
                        core_kvs = core_kvs_cur
                    loops_run = loop_idx + 1
                    if need_score_now or need_kv_now:
                        h_coda, coda_kvs_cur = self._run_dense_range(
                            h_core, c.core_end, c.n_layers, need_kv=need_kv_now,
                            use_grad_checkpoint=(use_grad_checkpoint and not need_kv_now)
                        )
                        if need_kv_now:
                            coda_kvs = coda_kvs_cur
                        if need_score_now:
                            scores_l = self._score_heads_from_states(
                                h_coda, dec_pos, ctrl_positions, ctrl_valid_mask, app_positions, app_valid_mask
                            )
                            all_outs.append(scores_l)

                if (
                    not return_all_loops
                    and n_loops is None
                    and not self.training
                    and b == 1
                    and float(all_outs[-1]["halt_prob"].item()) >= halt_threshold
                ):
                    break

        final = all_outs[-1]
        full_kv = (prelude_kvs + core_kvs + coda_kvs) if return_kv else None
        mor_aux_loss = (
            torch.stack([(p - keep_ratio).pow(2) for p in mor_route_probs]).mean()
            if mor_route_probs
            else torch.tensor(0.0, device=device)
        )
        return {
            **final,
            "loops_run": loops_run,
            "effective_layers": c.n_layers + (loops_run - 1) * (c.core_end - c.core_start),
            "mor_active_counts": mor_active_counts,
            "mor_aux_loss": mor_aux_loss,
            "prefix_cache_hit": use_prefix_cache,
            "all_loop_outputs": all_outs if return_all_loops else None,
            "kv_cache": full_kv,
            "seq_len": t,
        }

    def forward_lpt_writer_from_kv(
        self,
        prefix_kvs: List[Tuple[torch.Tensor, torch.Tensor, int]],
        prefix_lens: torch.Tensor,          # [B_w]
        payload_ids: torch.Tensor,          # [B_w, S]
        payload_tgt_mask: torch.Tensor,     # [B_w, S] bool
        row_indices: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Fast 1-pass Shared-KV LPT writer loss reading the deep R-looped working memory!"""
        b = payload_ids.shape[0]
        p_len = int(prefix_kvs[0][0].shape[2])
        s_len = payload_ids.shape[1]
        device = payload_ids.device

        p_idx = torch.arange(p_len, device=device).unsqueeze(0)
        prefix_valid = p_idx < prefix_lens.unsqueeze(1)
        q_idx = torch.arange(s_len, device=device).unsqueeze(1)
        k_pay = torch.arange(s_len, device=device).unsqueeze(0)
        pay_causal = (k_pay <= q_idx).unsqueeze(0).expand(b, s_len, s_len)
        attn_mask = torch.cat(
            [prefix_valid.unsqueeze(1).expand(b, s_len, p_len), pay_causal], dim=-1
        ).unsqueeze(1)

        h_pay = self.embed_tokens(payload_ids[:, :-1])
        s_in = h_pay.shape[1]
        attn_mask_in = attn_mask[:, :, :s_in, : p_len + s_in]
        pay_pos = (prefix_lens.unsqueeze(1) + torch.arange(s_in, device=device).unsqueeze(0)).clamp(
            0, self.cfg.max_seq_len - 1
        )

        for layer_idx, layer in enumerate(self.layers):
            k_p, v_p, _ = prefix_kvs[layer_idx]
            if row_indices is not None:
                k_p = k_p[row_indices]
                v_p = v_p[row_indices]
            attn = layer.self_attn
            ln_x = layer.input_layernorm(h_pay)
            q, k, v = attn._project_qkv(ln_x)
            q = apply_rope_indexed(q, self.rope_cos, self.rope_sin, pay_pos)
            k = apply_rope_indexed(k, self.rope_cos, self.rope_sin, pay_pos)
            k_all = torch.cat([k_p, k], dim=2)
            v_all = torch.cat([v_p, v], dim=2)
            ao = _sdpa(q, k_all, v_all, n_rep=attn.n_rep, attn_mask=attn_mask_in, is_causal=False)
            ao = ao.transpose(1, 2).contiguous().view(b, s_in, attn.q_dim)
            h_pay = h_pay + attn.o_proj(ao)
            h_pay = h_pay + layer.mlp(layer.post_attention_layernorm(h_pay))

        hn = self.norm(h_pay)
        if hasattr(self.embed_tokens, "lm_logits"):
            logits = self.embed_tokens.lm_logits(hn, None)
        else:
            logits = F.linear(hn, self.embed_tokens.weight)
        targets = payload_ids[:, 1:].masked_fill(~payload_tgt_mask[:, 1:], -100)
        return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), ignore_index=-100)

    @torch.no_grad()
    def generate_payload_cached(
        self,
        suffix_ids: torch.Tensor,          # [1, S]
        kv_cache: List[Tuple[torch.Tensor, torch.Tensor, int]],
        pos_offset: int,
        eos_token_ids: Tuple[int, ...],
        max_new_tokens: int = 36,
        shortlist_ids: Optional[torch.Tensor] = None,
    ) -> List[int]:
        """Fast 1x-KV autoregressive Micro-Writer reading deep R-looped working memory!"""
        cur_ids = suffix_ids
        cur_pos = pos_offset
        max_total = min(self.cfg.max_seq_len, pos_offset + suffix_ids.shape[1] + max_new_tokens + 2)
        cur_kv = []
        for k0, v0, ln in kv_cache:
            kb = torch.empty((k0.shape[0], k0.shape[1], max_total, k0.shape[3]), dtype=k0.dtype, device=k0.device)
            vb = torch.empty((v0.shape[0], v0.shape[1], max_total, v0.shape[3]), dtype=v0.dtype, device=v0.device)
            kb[:, :, :ln, :] = k0
            vb[:, :, :ln, :] = v0
            cur_kv.append((kb, vb, ln))

        out_tokens: List[int] = []
        use_quant_lm = hasattr(self.embed_tokens, "lm_logits")
        w_lm = None if use_quant_lm else (
            self.embed_tokens.weight[shortlist_ids] if shortlist_ids is not None else self.embed_tokens.weight
        )

        for _ in range(max_new_tokens):
            if cur_pos + cur_ids.shape[1] >= max_total:
                break
            h = self.embed_tokens(cur_ids)
            for idx, layer in enumerate(self.layers):
                h, cur_kv[idx] = layer(
                    h, self.rope_cos, self.rope_sin, is_causal=True, kv_cache=cur_kv[idx], pos_offset=cur_pos
                )
            cur_pos += cur_ids.shape[1]
            hn = self.norm(h[:, -1, :])
            if use_quant_lm:
                logits = self.embed_tokens.lm_logits(hn, shortlist_ids)
            else:
                logits = F.linear(hn, w_lm)
            best_i = int(logits.argmax(dim=-1).item())
            nxt = int(shortlist_ids[best_i].item()) if shortlist_ids is not None else best_i
            if nxt in eos_token_ids:
                break
            out_tokens.append(nxt)
            cur_ids = torch.tensor([[nxt]], dtype=torch.long, device=suffix_ids.device)
        return out_tokens

    @torch.no_grad()
    def generate_select_option_trie(
        self,
        suffix_ids: torch.Tensor,
        kv_cache: List[Tuple[torch.Tensor, torch.Tensor, int]],
        pos_offset: int,
        option_token_seqs: List[List[int]],
    ) -> int:
        """Exact Option-Trie Constrained Short-Circuit Decoding for `<select>` (often 1 decode step!)."""
        if len(option_token_seqs) <= 1:
            return 0
        alive = list(range(len(option_token_seqs)))
        max_steps = max((len(s) for s in option_token_seqs), default=1)
        max_total = min(self.cfg.max_seq_len, pos_offset + suffix_ids.shape[1] + max_steps + 2)
        cur_kv = []
        for k0, v0, ln in kv_cache:
            kb = torch.empty((k0.shape[0], k0.shape[1], max_total, k0.shape[3]), dtype=k0.dtype, device=k0.device)
            vb = torch.empty((v0.shape[0], v0.shape[1], max_total, v0.shape[3]), dtype=v0.dtype, device=v0.device)
            kb[:, :, :ln, :] = k0
            vb[:, :, :ln, :] = v0
            cur_kv.append((kb, vb, ln))

        cur_ids = suffix_ids
        cur_pos = pos_offset
        use_quant_lm = hasattr(self.embed_tokens, "lm_logits")

        for step_i in range(max_steps):
            cand_toks = sorted({option_token_seqs[idx][step_i] for idx in alive if step_i < len(option_token_seqs[idx])})
            if not cand_toks:
                break
            if len(cand_toks) == 1:
                chosen_tok = cand_toks[0]
                next_alive = [
                    idx for idx in alive if step_i < len(option_token_seqs[idx]) and option_token_seqs[idx][step_i] == chosen_tok
                ]
                if len(next_alive) == 1:
                    return next_alive[0]
            h = self.embed_tokens(cur_ids)
            for idx, layer in enumerate(self.layers):
                h, cur_kv[idx] = layer(
                    h, self.rope_cos, self.rope_sin, is_causal=True, kv_cache=cur_kv[idx], pos_offset=cur_pos
                )
            cur_pos += cur_ids.shape[1]
            cand_t = torch.tensor(cand_toks, dtype=torch.long, device=suffix_ids.device)
            hn = self.norm(h[:, -1, :])
            if use_quant_lm:
                logits = self.embed_tokens.lm_logits(hn, cand_t)
            else:
                logits = F.linear(hn, self.embed_tokens.weight[cand_t])
            chosen_tok = cand_toks[int(logits.argmax(dim=-1).item())]
            alive = [
                idx for idx in alive if step_i < len(option_token_seqs[idx]) and option_token_seqs[idx][step_i] == chosen_tok
            ]
            if len(alive) == 1:
                return alive[0]
            cur_ids = torch.tensor([[chosen_tok]], dtype=torch.long, device=suffix_ids.device)
        return alive[0] if alive else 0

    @torch.no_grad()
    def act_step(
        self,
        step_input: Dict[str, Any],
        tok: Any = None,
        n_loops: Optional[int] = None,
        halt_threshold: float = 0.85,
        mor_keep_ratio: Optional[float] = None,
        use_prefix_cache: bool = True,
        mask_blocked_controls: bool = True,
        enable_html_physics_mask: bool = True,
        max_new_tokens: int = 44,
    ) -> Dict[str, Any]:
        """Unified plug-and-play inference step compatible with `v3_engine` and `mobile_arena`."""
        t0 = time.perf_counter()
        if tok is None:
            if not hasattr(self, "_cached_tok") or self._cached_tok is None:
                from research.browser150m.model_v3.v3_encoder import load_v3_tokenizer
                self._cached_tok = load_v3_tokenizer(self.cfg.preset)
            tok = self._cached_tok
        sp = get_v3_special_ids(tok)
        enc = encode_v3_step_dict(
            tok=tok,
            step_input=step_input,
            max_seq_len=min(896, self.cfg.max_seq_len - 64),
            n_latent_thoughts=self.cfg.n_latent_thoughts,
        )
        device = next(self.parameters()).device
        input_ids = torch.tensor([enc["input_ids"]], dtype=torch.long, device=device)
        dec_pos = torch.tensor([enc["dec_pos"]], dtype=torch.long, device=device)
        lat_pos = (
            torch.tensor([enc["latent_positions"]], dtype=torch.long, device=device)
            if enc["latent_positions"]
            else None
        )
        ctrl_pos = torch.tensor([enc["ctrl_positions"] or [0]], dtype=torch.long, device=device)
        ctrl_valid = torch.tensor([enc["ctrl_valid"] or [False]], dtype=torch.bool, device=device)
        app_pos = torch.tensor([enc["app_positions"] or [0]], dtype=torch.long, device=device)
        app_valid = torch.tensor([enc["app_valid"] or [False]], dtype=torch.bool, device=device)

        # Auto-build / auto-invalidate Cross-Turn Persistent Prefix KV-Cache
        active_prefix_cache: Optional[PrefixKVCache] = None
        prefix_was_hit = False
        if use_prefix_cache and enc["static_prefix_len"] > 0:
            if (
                self._task_prefix_cache is not None
                and self._task_prefix_cache.prefix_hash == enc["prefix_hash"]
            ):
                prefix_was_hit = True
            else:
                self._task_prefix_cache = self.build_static_prefix_cache(
                    input_ids[:, : enc["static_prefix_len"]], enc["prefix_hash"]
                )
            active_prefix_cache = self._task_prefix_cache

        out = self.forward_v3(
            input_ids=input_ids,
            dec_pos=dec_pos,
            ctrl_positions=ctrl_pos,
            ctrl_valid_mask=ctrl_valid,
            app_positions=app_pos,
            app_valid_mask=app_valid,
            latent_positions=lat_pos,
            n_loops=n_loops,
            halt_threshold=halt_threshold,
            mor_keep_ratio=mor_keep_ratio,
            prefix_cache=active_prefix_cache,
            return_all_loops=False,
            return_kv=True,
        )

        op_logits = out["op_logits"][0].clone()
        ctrl_logits = out["ctrl_logits"][0].clone()
        app_logits = out["app_logits"][0].clone()

        # 100% general HTML-physics validity masking (zero app/task logic):
        # 1) Never SWITCH_APP on single-app tasks or to the currently open app URL.
        # 2) Never SELECT unless a <select> with non-empty options exists (and point only to SEL).
        # 3) Never TYPE unless an editable input (INP/TXT/TEXTAREA) exists (and point only to editable).
        if enable_html_physics_mask:
            op_logits, app_logits, sel_mask, type_mask = apply_html_physics_masks(
                op_logits=op_logits,
                app_logits=app_logits,
                enc=enc,
                current_url=str(step_input.get("url", "") or ""),
            )
        else:
            sel_mask = None
            type_mask = None

        op_id = int(op_logits.argmax().item())
        op_name = V3_OPS[op_id]
        save_note = bool(torch.sigmoid(out["save_note_logit"][0]).item() >= 0.5)

        if enc["ctrl_ids"]:
            allowed_list = list(enc["ctrl_allowed"]) if mask_blocked_controls else [True] * len(enc["ctrl_ids"])
            if enable_html_physics_mask and op_name == "SELECT" and sel_mask is not None and any(sel_mask):
                cand = [s and a for s, a in zip(sel_mask, allowed_list)]
                use_mask = cand if any(cand) else sel_mask
            elif enable_html_physics_mask and op_name == "TYPE" and type_mask is not None and any(type_mask):
                cand = [t and a for t, a in zip(type_mask, allowed_list)]
                use_mask = cand if any(cand) else type_mask
            else:
                use_mask = allowed_list if any(allowed_list) else [True] * len(enc["ctrl_ids"])
            mask_t = torch.tensor(use_mask, dtype=torch.bool, device=device)
            ctrl_logits = ctrl_logits.masked_fill(~mask_t, -1e9)

        ctrl_local_idx = int(ctrl_logits.argmax().item()) if enc["ctrl_ids"] else 0
        target_ctrl_id = enc["ctrl_ids"][ctrl_local_idx] if enc["ctrl_ids"] else 0

        app_idx = int(app_logits.argmax().item()) if enc["app_paths"] else 0
        target_app = enc["app_paths"][app_idx] if enc["app_paths"] else str(step_input.get("url", ""))

        def _gen(header: str, max_toks: int = max_new_tokens, stop_on_nl: bool = True) -> str:
            suf = torch.tensor([tok.encode(header).ids], dtype=torch.long, device=device)
            toks = self.generate_payload_cached(
                suffix_ids=suf,
                kv_cache=out["kv_cache"],
                pos_offset=int(out["seq_len"]),
                eos_token_ids=sp["eos_line_ids"] if stop_on_nl else sp["eos_ids"],
                max_new_tokens=max_toks,
            )
            return tok.decode(toks).strip()

        note_txt = ""
        action_dict: Dict[str, Any] = {}

        if op_name == "CLICK":
            if save_note:
                note_txt = _gen(" CLICK\nNOTE: ", max_toks=24, stop_on_nl=True)
            action_dict = {"action": "click", "id": target_ctrl_id, "text": ""}
        elif op_name == "TYPE":
            if save_note:
                raw = _gen(" TYPE\nNOTE: ", max_toks=max_new_tokens, stop_on_nl=False)
                if "\nVALUE:" in raw:
                    note_txt, val_txt = [x.strip() for x in raw.split("\nVALUE:", 1)]
                else:
                    val_txt = raw
            else:
                val_txt = _gen(" TYPE\nVALUE: ", max_toks=24, stop_on_nl=True)
            action_dict = {"action": "type", "id": target_ctrl_id, "text": val_txt}
        elif op_name == "SELECT":
            opts = enc["ctrl_options"][ctrl_local_idx] if enc["ctrl_options"] else []
            if opts:
                opt_seqs = [tok.encode(o).ids + [sp["eos_id"]] for o in opts]
                suf = torch.tensor([tok.encode(" SELECT\nVALUE: ").ids], dtype=torch.long, device=device)
                best_opt = self.generate_select_option_trie(suf, out["kv_cache"], int(out["seq_len"]), opt_seqs)
                val_txt = opts[best_opt]
            else:
                val_txt = _gen(" SELECT\nVALUE: ", max_toks=16, stop_on_nl=True)
            action_dict = {"action": "select", "id": target_ctrl_id, "text": val_txt}
        elif op_name == "SCROLL":
            scroll_dir = "up" if int(out["scroll_dir_logits"][0].argmax().item()) == 1 else "down"
            if save_note:
                note_txt = _gen(" SCROLL\nNOTE: ", max_toks=24, stop_on_nl=True)
            action_dict = {"action": "scroll", "text": scroll_dir}
        elif op_name == "SWITCH_APP":
            if save_note:
                note_txt = _gen(" SWITCH_APP\nNOTE: ", max_toks=24, stop_on_nl=True)
            action_dict = {"action": "navigate", "text": target_app}
        elif op_name == "CALC":
            expr = _gen(" CALC\nEXPR: ", max_toks=32, stop_on_nl=True)
            note_txt = expr
            action_dict = {"action": "calc", "text": expr}
        elif op_name == "ASK_USER":
            msg = _gen(" ASK_USER\nMSG: ", max_toks=max_new_tokens, stop_on_nl=True)
            action_dict = {"action": "ask_user", "text": msg}
        else:  # FINAL_ANSWER
            msg = _gen(" FINAL_ANSWER\nMSG: ", max_toks=max_new_tokens, stop_on_nl=True)
            action_dict = {"action": "done", "text": msg}

        action_dict["_brain_meta"] = {
            "brain": f"BrowserBrainV3({self.cfg.preset})",
            "op": op_name,
            "loops": int(out["loops_run"]),
            "eff_layers": int(out["effective_layers"]),
            "mor_active_counts": list(out["mor_active_counts"]),
            "prefix_cache_hit": bool(prefix_was_hit),
            "note": note_txt,
            "progress": round(float(out["progress"][0].item()), 4),
            "uncertainty": round(float(out["uncertainty"][0].item()), 4),
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }
        return action_dict

    def export_config_dict(self) -> Dict[str, Any]:
        return asdict(self.cfg)


EDITABLE_HTML_KINDS = ("INP", "TXT", "TEXTAREA")


def _same_app_url(current_url: str, app_path: str) -> bool:
    """Pure URL/path comparison checking whether `current_url` is already inside `app_path`."""
    cu = (current_url or "").strip()
    ap = (app_path or "").strip()
    if not cu or not ap:
        return False
    if cu == ap:
        return True
    p_cur = urlparse(cu)
    p_app = urlparse(ap)
    if p_cur.netloc and p_app.netloc and p_cur.netloc.lower() != p_app.netloc.lower():
        return False
    c_path = p_cur.path.rstrip("/") or "/"
    a_path = p_app.path.rstrip("/") or "/"
    if c_path == a_path:
        return True
    if a_path != "/" and c_path.startswith(a_path + "/"):
        return True
    return False


def apply_html_physics_masks(
    op_logits: torch.Tensor,
    app_logits: torch.Tensor,
    enc: Dict[str, Any],
    current_url: str = "",
) -> Tuple[torch.Tensor, torch.Tensor, List[bool], List[bool]]:
    """100% general HTML-physics validity masks on op_logits & app_logits (zero app/task logic!).

    Rules:
      1. `SWITCH_APP`: masked to `-inf` when `<= 1` available apps (or all match `current_url`).
         When `> 1`, the currently open app's index in `app_logits` is masked to `-inf`.
      2. `SELECT`: masked to `-inf` unless at least one control has `kind == "SEL"` and non-empty `options`.
      3. `TYPE`: masked to `-inf` unless at least one control has `kind in ("INP", "TXT", "TEXTAREA")`.
      4. `CLICK`: masked to `-inf` if zero interactive controls exist on screen.
    """
    op_out = op_logits.clone()
    app_out = app_logits.clone()

    # 1. SWITCH_APP validity
    app_paths: List[str] = list(enc.get("app_paths", []) or [])
    if len(app_paths) <= 1:
        op_out[V3_OP_TO_ID["SWITCH_APP"]] = -1e9
    else:
        other_mask = [not _same_app_url(current_url, p) for p in app_paths]
        if any(other_mask):
            m_app = torch.tensor(other_mask, dtype=torch.bool, device=app_out.device)
            app_out = app_out.masked_fill(~m_app, -1e9)
        else:
            op_out[V3_OP_TO_ID["SWITCH_APP"]] = -1e9

    # 2. Control-kind validity (SELECT / TYPE / CLICK)
    ctrl_ids: List[int] = list(enc.get("ctrl_ids", []) or [])
    ctrl_kinds: List[str] = list(enc.get("ctrl_kinds", []) or [])
    ctrl_options: List[List[str]] = list(enc.get("ctrl_options", []) or [])
    if len(ctrl_kinds) != len(ctrl_ids):
        ctrl_kinds = ["BTN"] * len(ctrl_ids)
    if len(ctrl_options) != len(ctrl_ids):
        ctrl_options = [[] for _ in ctrl_ids]

    sel_mask = [(k == "SEL" and len(opts) > 0) for k, opts in zip(ctrl_kinds, ctrl_options)]
    type_mask = [(k in EDITABLE_HTML_KINDS) for k in ctrl_kinds]

    if not ctrl_ids:
        op_out[V3_OP_TO_ID["CLICK"]] = -1e9
    if not any(sel_mask):
        op_out[V3_OP_TO_ID["SELECT"]] = -1e9
    if not any(type_mask):
        op_out[V3_OP_TO_ID["TYPE"]] = -1e9

    return op_out, app_out, sel_mask, type_mask
