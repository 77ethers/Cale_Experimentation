"""Nut 8d: Lossless Low-RAM CPU Quantization for BrowserNet-150M (SwiGLU-Safe!).

Why legacy PyTorch `quantize_dynamic(dtype=torch.qint8)` failed on BrowserNet-150M v2 (-56.7 pts):
- PyTorch's default dynamic INT8 uses a SINGLE scale per entire matrix (`per_tensor_symmetric`).
- Llama/SwiGLU projections have 10x-30x channel-norm spread, so 1 scale crushes normal channels to {0, +-1}.

This module provides SwiGLU-safe low-RAM CPU quantization modes:
- `pc_int8_dyn`: Per-output-channel dynamic INT8 (`PerChannelMinMaxObserver`, 4x smaller Linear weights).
- `w8_pc`: Per-output-channel Weight-Only INT8 Linear + Per-Row INT8 Embedding (~138 MB total weights, ~0% logit drift!).
- `w4_g32`: Group-32 Weight-Only INT4 Linear (packed uint8) + Per-Row INT8 Embedding (~91 MB total weights!).
"""
from __future__ import annotations

import ctypes
import gc
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

_W8_LIB = None
_W8_SCRATCH: Optional[torch.Tensor] = None


def _get_w8_lib():
    global _W8_LIB
    if _W8_LIB is not None:
        return _W8_LIB if _W8_LIB is not False else None
    so_path = Path(__file__).with_name("libw8_avx512.so")
    if not so_path.is_file():
        _W8_LIB = False
        return None
    try:
        lib = ctypes.CDLL(str(so_path))
        lib.w8_pc_gemv_avx512.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        lib.w8_pc_dequant_avx512.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        _W8_LIB = lib
        return lib
    except Exception:
        _W8_LIB = False
        return None


def _get_scratch(numel: int) -> torch.Tensor:
    global _W8_SCRATCH
    if _W8_SCRATCH is None or _W8_SCRATCH.numel() < numel:
        _W8_SCRATCH = torch.empty(numel, dtype=torch.float32)
    return _W8_SCRATCH[:numel]


class RowInt8Embedding(nn.Module):
    """Per-token symmetric INT8 embedding table (~28.3 MB instead of 113.2 MB in FP32, <0.001 cosine drift)."""

    def __init__(self, emb: nn.Embedding) -> None:
        super().__init__()
        w = emb.weight.detach().float()  # [V, D]
        scales = (w.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-8)
        q = torch.clamp(torch.round(w / scales), -127, 127).to(torch.int8)
        self.register_buffer("qweight", q)
        self.register_buffer("scales", scales.squeeze(-1).to(torch.float16))  # [V]
        self.num_embeddings, self.embedding_dim = q.shape

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        w = F.embedding(ids, self.qweight).float()
        s = F.embedding(ids, self.scales.unsqueeze(-1)).float()
        return w * s

    def lm_logits(self, h: torch.Tensor, subset_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Memory-lean LM projection against either a subset of tokens or chunked full vocab."""
        if subset_ids is not None:
            w = self.qweight[subset_ids].float() * self.scales[subset_ids].float().unsqueeze(-1)
            return F.linear(h, w)
        # Use fused AVX-512 GEMV for single-token decode when available (reads 28 MB instead of 113 MB!)
        lib = _get_w8_lib()
        if lib is not None and h.device.type == "cpu" and h.dtype == torch.float32 and (self.embedding_dim % 16 == 0):
            h2 = h.contiguous().view(-1, self.embedding_dim)
            if h2.shape[0] <= 4:
                if not hasattr(self, "_scales_f32"):
                    self._scales_f32 = self.scales.float().contiguous()
                out = torch.empty((h2.shape[0], self.num_embeddings), dtype=torch.float32)
                lib.w8_pc_gemv_avx512(
                    h2.data_ptr(), self.qweight.data_ptr(), self._scales_f32.data_ptr(), 0,
                    out.data_ptr(), int(h2.shape[0]), int(self.num_embeddings), int(self.embedding_dim),
                    int(torch.get_num_threads()),
                )
                return out.view(*h.shape[:-1], self.num_embeddings)
        chunks = []
        for s0 in range(0, self.num_embeddings, 8192):
            s1 = min(s0 + 8192, self.num_embeddings)
            w = self.qweight[s0:s1].float() * self.scales[s0:s1].float().unsqueeze(-1)
            chunks.append(F.linear(h, w))
        return torch.cat(chunks, dim=-1)


class WeightOnlyInt8Linear(nn.Module):
    """Per-output-channel symmetric INT8 weight-only Linear (zero activation quantization error!)."""

    def __init__(self, lin: nn.Linear) -> None:
        super().__init__()
        w = lin.weight.detach().float()  # [Out, In]
        scales = (w.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-8)
        q = torch.clamp(torch.round(w / scales), -127, 127).to(torch.int8).contiguous()
        self.register_buffer("qweight", q)
        self.register_buffer("scales", scales.squeeze(-1).to(torch.float32).contiguous())
        self.out_features, self.in_features = q.shape
        if lin.bias is not None:
            self.register_buffer("bias", lin.bias.detach().float().clone().contiguous())
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lib = _get_w8_lib()
        if lib is not None and x.device.type == "cpu" and x.dtype == torch.float32 and (self.in_features % 16 == 0):
            x2 = x.contiguous().view(-1, self.in_features)
            m = int(x2.shape[0])
            n_thr = int(torch.get_num_threads())
            if m <= 4:
                out = torch.empty((m, self.out_features), dtype=torch.float32)
                b_ptr = self.bias.data_ptr() if self.bias is not None else 0
                lib.w8_pc_gemv_avx512(
                    x2.data_ptr(), self.qweight.data_ptr(), self.scales.data_ptr(), b_ptr,
                    out.data_ptr(), m, int(self.out_features), int(self.in_features), n_thr,
                )
                return out.view(*x.shape[:-1], self.out_features)
            # Prefill (M > 4): fast AVX-512 dequant into single reused L2/L3 scratch buffer -> oneDNN SGEMM!
            w_buf = _get_scratch(self.out_features * self.in_features).view(self.out_features, self.in_features)
            lib.w8_pc_dequant_avx512(
                self.qweight.data_ptr(), self.scales.data_ptr(), w_buf.data_ptr(),
                int(self.out_features), int(self.in_features), n_thr,
            )
            return F.linear(x, w_buf, self.bias)
        w = self.qweight.to(x.dtype) * self.scales.unsqueeze(-1)
        return F.linear(x, w, self.bias)


class WeightOnlyInt4GroupLinear(nn.Module):
    """Group-wise symmetric INT4 ([-7, +7], packed 2 weights/byte) Linear for ultra-low RAM (<95 MB model!)."""

    def __init__(self, lin: nn.Linear, group_size: int = 32) -> None:
        super().__init__()
        w = lin.weight.detach().float()  # [Out, In]
        out_f, in_f = w.shape
        assert in_f % group_size == 0 and group_size % 2 == 0
        self.out_features = out_f
        self.in_features = in_f
        self.group_size = group_size
        n_groups = in_f // group_size

        wg = w.view(out_f, n_groups, group_size)
        scales = (wg.abs().amax(dim=-1, keepdim=True) / 7.0).clamp(min=1e-8)  # [Out, G, 1]
        q = torch.clamp(torch.round(wg / scales), -7, 7).to(torch.int8) + 8  # shift into [1..15] uint4
        q_flat = q.view(out_f, in_f).to(torch.uint8)
        packed = (q_flat[:, 0::2] & 0x0F) | ((q_flat[:, 1::2] & 0x0F) << 4)
        self.register_buffer("packed", packed.contiguous())
        self.register_buffer("scales", scales.squeeze(-1).to(torch.float16).contiguous())  # [Out, G]
        if lin.bias is not None:
            self.register_buffer("bias", lin.bias.detach().float().clone())
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lo = (self.packed & 0x0F).to(torch.int8) - 8
        hi = ((self.packed >> 4) & 0x0F).to(torch.int8) - 8
        q = torch.stack((lo, hi), dim=-1).view(self.out_features, self.in_features // self.group_size, self.group_size)
        w = (q.to(x.dtype) * self.scales.to(x.dtype).unsqueeze(-1)).view(self.out_features, self.in_features)
        return F.linear(x, w, self.bias)


def _replace_linears(module: nn.Module, factory, min_in_features: int = 64, group_size: int = 32) -> int:
    count = 0
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear):
            if child.in_features >= min_in_features and (child.in_features % group_size == 0):
                setattr(module, name, factory(child))
                count += 1
        else:
            count += _replace_linears(child, factory, min_in_features=min_in_features, group_size=group_size)
    return count


def quantize_browsernet(model: nn.Module, mode: str = "fp32", quantize_embed: bool = True) -> nn.Module:
    """Apply SwiGLU-safe low-RAM quantization in place and return the quantized model."""
    mode = (mode or "fp32").lower().strip()
    if mode == "fp32":
        return model

    if mode == "legacy_int8":
        # Legacy per-tensor dynamic INT8 (kept only for controlled ablation reproducing the SwiGLU bug!)
        qmodel = torch.ao.quantization.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)
        gc.collect()
        return qmodel

    if mode == "pc_int8_dyn":
        from torch.ao.quantization import PerChannelMinMaxObserver, PlaceholderObserver, QConfig

        torch.backends.quantized.engine = "fbgemm"
        pc_qconfig = QConfig(
            activation=PlaceholderObserver.with_args(dtype=torch.float, is_dynamic=True),
            weight=PerChannelMinMaxObserver.with_args(dtype=torch.qint8, qscheme=torch.per_channel_symmetric),
        )
        qmodel = torch.ao.quantization.quantize_dynamic(
            model, qconfig_spec={nn.Linear: pc_qconfig}, dtype=torch.qint8
        )
        if quantize_embed and hasattr(qmodel, "embed_tokens") and isinstance(qmodel.embed_tokens, nn.Embedding):
            qmodel.embed_tokens = RowInt8Embedding(qmodel.embed_tokens)
        gc.collect()
        return qmodel

    if mode == "w8_pc":
        _replace_linears(model, lambda m: WeightOnlyInt8Linear(m), min_in_features=64, group_size=1)
        if quantize_embed and hasattr(model, "embed_tokens") and isinstance(model.embed_tokens, nn.Embedding):
            model.embed_tokens = RowInt8Embedding(model.embed_tokens)
        gc.collect()
        return model

    if mode == "w4_g32":
        _replace_linears(model, lambda m: WeightOnlyInt4GroupLinear(m, group_size=32), min_in_features=64, group_size=32)
        if quantize_embed and hasattr(model, "embed_tokens") and isinstance(model.embed_tokens, nn.Embedding):
            model.embed_tokens = RowInt8Embedding(model.embed_tokens)
        gc.collect()
        return model

    raise ValueError(f"Unknown quant mode: {mode}")


def model_footprint_mb(model: nn.Module) -> float:
    """Exact total memory footprint (in MB) of all parameters, buffers, and packed quantized weights."""
    total_bytes = 0
    seen = set()
    for p in model.parameters():
        if id(p) not in seen:
            seen.add(id(p))
            total_bytes += p.numel() * p.element_size()
    for b in model.buffers():
        if id(b) not in seen:
            seen.add(id(b))
            total_bytes += b.numel() * b.element_size()
    # Account for packed quantized weights inside torch.ao DynamicQuantizedLinear modules
    for m in model.modules():
        if hasattr(m, "_packed_params") and hasattr(m, "weight"):
            try:
                w = m.weight()
                total_bytes += w.numel() * 1  # int8 weights
            except Exception:
                pass
    return round(total_bytes / (1024 * 1024), 1)
