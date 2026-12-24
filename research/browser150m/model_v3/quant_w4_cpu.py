"""BrowserBrain-v3: Real AVX-512 W4-G32 / W4-G64 Packed CPU Quantizer (SwiGLU-Safe!).

Features:
- Split-Nibble 32-weight sub-block packing (`lo = w[0..15]`, `hi = w[16..31]` per 16 bytes)
  so a single AVX-512 128-bit load unpacks 32 INT4 weights into two 512-bit ZMM FP32
  vectors with zero shuffles and zero scratch heap allocations.
- FP16-aligned group scales (`G=32` -> 4.50 bits/param; `G=64` -> 4.25 bits/param):
  quantization uses the exact FP16-rounded scale used at dequantization time.
- Fused AVX-512 GEMV for decode (`M <= 4`), reading ~0.53-0.56 bytes/weight from RAM
  (almost 2x less memory bandwidth than W8-PC!).
- Fast AVX-512 in-place dequantization into a single reusable FP32 scratch buffer +
  Intel oneDNN AVX-512 SGEMM for prefill (`M > 4`).
- `RowInt4GroupEmbedding` compresses giant multilingual vocabularies (e.g. Qwen3's 152K
  embedding table) from 622 MB FP32 / 148 MB INT8 down to ~79 MB W4-G64 with fused
  AVX-512 full-vocab and shortlist `lm_logits` decoding!
- Pure-PyTorch fallback (`use_avx512=False`) guaranteed bit-close (`<1e-4`) to the C++
  AVX-512 kernel for portable execution and strict parity auditing.
"""
from __future__ import annotations

import ctypes
import gc
import subprocess
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

_W4_LIB = None
_W4_SCRATCH: Optional[torch.Tensor] = None

SENSITIVE_MODULE_PREFIXES = (
    "op_head",
    "ctrl_q",
    "ctrl_k",
    "ctrl_bias",
    "app_q",
    "app_k",
    "app_bias",
    "save_note_head",
    "scroll_dir_head",
    "halt_head",
    "critic_head",
    "entry_gates",
    "mid_specializers",
    "mor_routers",
)


def compile_w4_avx512(force: bool = False) -> Optional[Path]:
    """Compile w4_avx512.cpp -> libw4_avx512.so linked to PyTorch's own libgomp (single OpenMP pool!)."""
    src = Path(__file__).with_name("w4_avx512.cpp")
    so = Path(__file__).with_name("libw4_avx512.so")
    if so.is_file() and not force and so.stat().st_mtime >= src.stat().st_mtime:
        return so
    if not src.is_file():
        return None
    torch_lib = Path(torch.__file__).resolve().parent / "lib"
    cmd = [
        "g++",
        "-O3",
        "-march=native",
        "-fopenmp",
        "-shared",
        "-fPIC",
        str(src),
        "-o",
        str(so),
    ]
    if (torch_lib / "libgomp.so.1").is_file():
        cmd += [f"-L{torch_lib}", f"-Wl,-rpath,{torch_lib}", "-lgomp"]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Failed to compile w4_avx512.cpp:\n{res.stderr}")
    return so


def _get_w4_lib():
    global _W4_LIB
    if _W4_LIB is not None:
        return _W4_LIB if _W4_LIB is not False else None
    so_path = Path(__file__).with_name("libw4_avx512.so")
    if not so_path.is_file():
        try:
            compiled = compile_w4_avx512(force=False)
            if compiled is None:
                _W4_LIB = False
                return None
            so_path = compiled
        except Exception:
            _W4_LIB = False
            return None
    try:
        lib = ctypes.CDLL(str(so_path))
        lib.w4_group_gemv_avx512.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        lib.w4_group_dequant_avx512.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        lib.w4_group_gemv_subset_avx512.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        lib.w8_pc_gemv_v3_avx512.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        lib.w8_pc_dequant_v3_avx512.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        lib.w4a_group_gemv_avx512.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        lib.w4a_group_dequant_avx512.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        lib.w4a_group_gemv_subset_avx512.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        _W4_LIB = lib
        return lib
    except Exception:
        _W4_LIB = False
        return None


def _get_scratch(numel: int) -> torch.Tensor:
    global _W4_SCRATCH
    if _W4_SCRATCH is None or _W4_SCRATCH.numel() < numel:
        _W4_SCRATCH = torch.empty(numel, dtype=torch.float32)
    return _W4_SCRATCH[:numel]


class V3RowInt8Embedding(nn.Module):
    """Per-token symmetric INT8 embedding using single-libgomp AVX-512 GEMV for LM decode."""

    def __init__(self, emb: nn.Embedding, use_avx512: bool = True) -> None:
        super().__init__()
        w = emb.weight.detach().float()
        scales = (w.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-8)
        q = torch.clamp(torch.round(w / scales), -127, 127).to(torch.int8).contiguous()
        self.register_buffer("qweight", q)
        self.register_buffer("scales", scales.squeeze(-1).to(torch.float16).contiguous())
        self.num_embeddings, self.embedding_dim = q.shape
        self.use_avx512 = use_avx512

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        w = F.embedding(ids, self.qweight).float()
        s = F.embedding(ids, self.scales.unsqueeze(-1)).float()
        return w * s

    def lm_logits(self, h: torch.Tensor, subset_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        if subset_ids is not None:
            w = self.qweight[subset_ids].float() * self.scales[subset_ids].float().unsqueeze(-1)
            return F.linear(h, w)
        lib = _get_w4_lib() if self.use_avx512 else None
        if lib is not None and h.device.type == "cpu" and h.dtype == torch.float32 and (self.embedding_dim % 16 == 0):
            h2 = h.contiguous().view(-1, self.embedding_dim)
            if h2.shape[0] <= 4:
                if not hasattr(self, "_scales_f32"):
                    self._scales_f32 = self.scales.float().contiguous()
                out = torch.empty((h2.shape[0], self.num_embeddings), dtype=torch.float32)
                lib.w8_pc_gemv_v3_avx512(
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


class V3WeightOnlyInt8Linear(nn.Module):
    """Per-output-channel symmetric INT8 weight-only Linear using single-libgomp AVX-512."""

    def __init__(self, lin: nn.Linear, use_avx512: bool = True) -> None:
        super().__init__()
        w = lin.weight.detach().float()
        scales = (w.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-8)
        q = torch.clamp(torch.round(w / scales), -127, 127).to(torch.int8).contiguous()
        self.register_buffer("qweight", q)
        self.register_buffer("scales", scales.squeeze(-1).to(torch.float32).contiguous())
        self.out_features, self.in_features = q.shape
        self.use_avx512 = use_avx512
        if lin.bias is not None:
            self.register_buffer("bias", lin.bias.detach().float().clone().contiguous())
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lib = _get_w4_lib() if self.use_avx512 else None
        if lib is not None and x.device.type == "cpu" and x.dtype == torch.float32 and (self.in_features % 16 == 0):
            x2 = x.contiguous().view(-1, self.in_features)
            m = int(x2.shape[0])
            n_thr = int(torch.get_num_threads())
            if m <= 4:
                out = torch.empty((m, self.out_features), dtype=torch.float32)
                b_ptr = self.bias.data_ptr() if self.bias is not None else 0
                lib.w8_pc_gemv_v3_avx512(
                    x2.data_ptr(), self.qweight.data_ptr(), self.scales.data_ptr(), b_ptr,
                    out.data_ptr(), m, int(self.out_features), int(self.in_features), n_thr,
                )
                return out.view(*x.shape[:-1], self.out_features)
            w_buf = _get_scratch(self.out_features * self.in_features).view(self.out_features, self.in_features)
            lib.w8_pc_dequant_v3_avx512(
                self.qweight.data_ptr(), self.scales.data_ptr(), w_buf.data_ptr(),
                int(self.out_features), int(self.in_features), n_thr,
            )
            return F.linear(x, w_buf, self.bias)
        w = self.qweight.to(x.dtype) * self.scales.unsqueeze(-1)
        return F.linear(x, w, self.bias)


RowInt8Embedding = V3RowInt8Embedding
WeightOnlyInt8Linear = V3WeightOnlyInt8Linear


def pack_w4_split_nibble(w: torch.Tensor, group_size: int = 32) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize [O, K] FP32 weights to symmetric [-7..+7] split-nibble uint8 + FP16 scales."""
    if group_size not in (32, 64):
        raise ValueError(f"group_size must be 32 or 64, got {group_size}")
    wf = w.detach().float()
    out_f, in_f = wf.shape
    if in_f % group_size != 0:
        raise ValueError(f"in_features={in_f} must be divisible by group_size={group_size}")

    n_groups = in_f // group_size
    wg = wf.view(out_f, n_groups, group_size)
    # Use FP16-rounded scales during quantization so quant & dequant use bit-identical scales!
    scales_f16 = (wg.abs().amax(dim=-1, keepdim=True) / 7.0).clamp(min=1e-7).to(torch.float16)
    scales_f32 = scales_f16.float().clamp(min=1e-7)
    q = torch.clamp(torch.round(wg / scales_f32), -7, 7).to(torch.int8)
    u = (q + 8).to(torch.uint8).view(out_f, in_f // 32, 32)
    # Split-nibble packing: lo = elements 0..15, hi = elements 16..31 in each 32-weight block
    packed = (u[:, :, :16] & 0x0F) | ((u[:, :, 16:32] & 0x0F) << 4)
    return packed.reshape(out_f, in_f // 2).contiguous(), scales_f16.squeeze(-1).contiguous()


def unpack_w4_split_nibble_torch(
    packed: torch.Tensor, scales: torch.Tensor, group_size: int = 32, dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    """Pure-PyTorch reference dequantization of split-nibble W4 weights [O, K/2] -> [O, K]."""
    out_f, k_half = packed.shape
    in_f = k_half * 2
    p_blk = packed.view(out_f, in_f // 32, 16)
    lo = (p_blk & 0x0F).to(torch.int8) - 8
    hi = ((p_blk >> 4) & 0x0F).to(torch.int8) - 8
    q = torch.cat((lo, hi), dim=-1).view(out_f, in_f // group_size, group_size)
    w = q.to(dtype) * scales.to(dtype).unsqueeze(-1)
    return w.view(out_f, in_f)


class WeightOnlyInt4GroupLinear(nn.Module):
    """Fast AVX-512 Split-Nibble W4-G32 / W4-G64 Weight-Only Linear (zero activation quant error!)."""

    def __init__(self, lin: nn.Linear, group_size: int = 32, use_avx512: bool = True) -> None:
        super().__init__()
        self.out_features = lin.out_features
        self.in_features = lin.in_features
        self.group_size = group_size
        self.use_avx512 = use_avx512

        packed, scales = pack_w4_split_nibble(lin.weight, group_size=group_size)
        self.register_buffer("packed", packed)
        self.register_buffer("scales", scales)
        if lin.bias is not None:
            self.register_buffer("bias", lin.bias.detach().float().clone().contiguous())
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lib = _get_w4_lib() if self.use_avx512 else None
        if lib is not None and x.device.type == "cpu" and x.dtype == torch.float32:
            x2 = x.contiguous().view(-1, self.in_features)
            m = int(x2.shape[0])
            n_thr = int(torch.get_num_threads())
            if m <= 4:
                out = torch.empty((m, self.out_features), dtype=torch.float32)
                b_ptr = self.bias.data_ptr() if self.bias is not None else 0
                lib.w4_group_gemv_avx512(
                    x2.data_ptr(),
                    self.packed.data_ptr(),
                    self.scales.data_ptr(),
                    b_ptr,
                    out.data_ptr(),
                    m,
                    int(self.out_features),
                    int(self.in_features),
                    int(self.group_size),
                    n_thr,
                )
                return out.view(*x.shape[:-1], self.out_features)
            # Prefill (M > 4): AVX-512 dequant into single reused L2/L3 scratch buffer -> oneDNN SGEMM!
            w_buf = _get_scratch(self.out_features * self.in_features).view(self.out_features, self.in_features)
            lib.w4_group_dequant_avx512(
                self.packed.data_ptr(),
                self.scales.data_ptr(),
                w_buf.data_ptr(),
                int(self.out_features),
                int(self.in_features),
                int(self.group_size),
                n_thr,
            )
            return F.linear(x, w_buf, self.bias)

        w = unpack_w4_split_nibble_torch(self.packed, self.scales, group_size=self.group_size, dtype=x.dtype)
        return F.linear(x, w, self.bias)


class RowInt4GroupEmbedding(nn.Module):
    """Split-Nibble W4-G32/G64 Embedding + Fused AVX-512 Full/Shortlist Tied LM Head.

    Compresses a 151,936 x 1024 embedding table (Qwen3-0.6B) from 622 MB FP32 / 148 MB INT8
    all the way down to 78.8 MB (W4-G64), with fast AVX-512 single-token LM decoding!
    """

    def __init__(self, emb: nn.Embedding, group_size: int = 64, use_avx512: bool = True) -> None:
        super().__init__()
        self.num_embeddings = emb.num_embeddings
        self.embedding_dim = emb.embedding_dim
        self.group_size = group_size
        self.use_avx512 = use_avx512

        packed, scales = pack_w4_split_nibble(emb.weight, group_size=group_size)
        self.register_buffer("packed", packed)
        self.register_buffer("scales", scales)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        # Unpack ONLY the looked-up token rows (fast even on 152K vocab!)
        flat_ids = ids.reshape(-1)
        p_sel = self.packed.index_select(0, flat_ids)
        s_sel = self.scales.index_select(0, flat_ids)
        out = unpack_w4_split_nibble_torch(p_sel, s_sel, group_size=self.group_size, dtype=torch.float32)
        return out.view(*ids.shape, self.embedding_dim)

    def lm_logits(self, h: torch.Tensor, subset_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Memory-lean tied LM logits using fused AVX-512 W4 GEMV (full vocab or shortlist)."""
        lib = _get_w4_lib() if self.use_avx512 else None
        if subset_ids is not None:
            if lib is not None and h.device.type == "cpu" and h.dtype == torch.float32:
                h2 = h.contiguous().view(-1, self.embedding_dim)
                sub = subset_ids.to(dtype=torch.int64).contiguous()
                m = int(h2.shape[0])
                s_len = int(sub.shape[0])
                out = torch.empty((m, s_len), dtype=torch.float32)
                lib.w4_group_gemv_subset_avx512(
                    h2.data_ptr(),
                    self.packed.data_ptr(),
                    self.scales.data_ptr(),
                    sub.data_ptr(),
                    out.data_ptr(),
                    m,
                    s_len,
                    int(self.embedding_dim),
                    int(self.group_size),
                    int(torch.get_num_threads()),
                )
                return out.view(*h.shape[:-1], s_len)
            p_sel = self.packed.index_select(0, subset_ids)
            s_sel = self.scales.index_select(0, subset_ids)
            w = unpack_w4_split_nibble_torch(p_sel, s_sel, group_size=self.group_size, dtype=h.dtype)
            return F.linear(h, w)

        if lib is not None and h.device.type == "cpu" and h.dtype == torch.float32:
            h2 = h.contiguous().view(-1, self.embedding_dim)
            m = int(h2.shape[0])
            if m <= 4:
                out = torch.empty((m, self.num_embeddings), dtype=torch.float32)
                lib.w4_group_gemv_avx512(
                    h2.data_ptr(),
                    self.packed.data_ptr(),
                    self.scales.data_ptr(),
                    0,
                    out.data_ptr(),
                    m,
                    int(self.num_embeddings),
                    int(self.embedding_dim),
                    int(self.group_size),
                    int(torch.get_num_threads()),
                )
                return out.view(*h.shape[:-1], self.num_embeddings)

        chunks = []
        for s0 in range(0, self.num_embeddings, 8192):
            s1 = min(s0 + 8192, self.num_embeddings)
            w = unpack_w4_split_nibble_torch(
                self.packed[s0:s1], self.scales[s0:s1], group_size=self.group_size, dtype=h.dtype
            )
            chunks.append(F.linear(h, w))
        return torch.cat(chunks, dim=-1)


def pack_w4a_split_nibble(w: torch.Tensor, group_size: int = 32) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize [O, K] FP32 weights to Asymmetric Affine Q4_1 [0..15] split-nibble uint8 + FP16 scales & zeros."""
    if group_size not in (32, 64):
        raise ValueError(f"group_size must be 32 or 64, got {group_size}")
    wf = w.detach().float()
    out_f, in_f = wf.shape
    if in_f % group_size != 0:
        raise ValueError(f"in_features={in_f} must be divisible by group_size={group_size}")

    n_groups = in_f // group_size
    wg = wf.view(out_f, n_groups, group_size)
    wmin = wg.amin(dim=-1, keepdim=True)
    wmax = wg.amax(dim=-1, keepdim=True)
    zeros_f16 = wmin.to(torch.float16)
    scales_f16 = ((wmax - zeros_f16.float()) / 15.0).clamp(min=1e-7).to(torch.float16)
    scales_f32 = scales_f16.float().clamp(min=1e-7)
    zeros_f32 = zeros_f16.float()
    q = torch.clamp(torch.round((wg - zeros_f32) / scales_f32), 0, 15).to(torch.uint8).view(out_f, in_f // 32, 32)
    packed = (q[:, :, :16] & 0x0F) | ((q[:, :, 16:32] & 0x0F) << 4)
    return (
        packed.reshape(out_f, in_f // 2).contiguous(),
        scales_f16.squeeze(-1).contiguous(),
        zeros_f16.squeeze(-1).contiguous(),
    )


def unpack_w4a_split_nibble_torch(
    packed: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    group_size: int = 32,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Pure-PyTorch reference dequantization of Asymmetric Affine W4A split-nibble weights."""
    out_f, k_half = packed.shape
    in_f = k_half * 2
    p_blk = packed.view(out_f, in_f // 32, 16)
    lo = (p_blk & 0x0F).to(torch.uint8)
    hi = ((p_blk >> 4) & 0x0F).to(torch.uint8)
    q = torch.cat((lo, hi), dim=-1).view(out_f, in_f // group_size, group_size)
    w = q.to(dtype) * scales.to(dtype).unsqueeze(-1) + zeros.to(dtype).unsqueeze(-1)
    return w.view(out_f, in_f)


class WeightOnlyAsymInt4GroupLinear(nn.Module):
    """Fast AVX-512 Asymmetric Affine Q4_1 (W4A-G32/G64, 16 full levels [0..15]) Linear."""

    def __init__(self, lin: nn.Linear, group_size: int = 32, use_avx512: bool = True) -> None:
        super().__init__()
        self.out_features = lin.out_features
        self.in_features = lin.in_features
        self.group_size = group_size
        self.use_avx512 = use_avx512

        packed, scales, zeros = pack_w4a_split_nibble(lin.weight, group_size=group_size)
        self.register_buffer("packed", packed)
        self.register_buffer("scales", scales)
        self.register_buffer("zeros", zeros)
        if lin.bias is not None:
            self.register_buffer("bias", lin.bias.detach().float().clone().contiguous())
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lib = _get_w4_lib() if self.use_avx512 else None
        if lib is not None and x.device.type == "cpu" and x.dtype == torch.float32:
            x2 = x.contiguous().view(-1, self.in_features)
            m = int(x2.shape[0])
            n_thr = int(torch.get_num_threads())
            if m <= 4:
                out = torch.empty((m, self.out_features), dtype=torch.float32)
                b_ptr = self.bias.data_ptr() if self.bias is not None else 0
                lib.w4a_group_gemv_avx512(
                    x2.data_ptr(), self.packed.data_ptr(), self.scales.data_ptr(), self.zeros.data_ptr(),
                    b_ptr, out.data_ptr(), m, int(self.out_features), int(self.in_features),
                    int(self.group_size), n_thr,
                )
                return out.view(*x.shape[:-1], self.out_features)
            w_buf = _get_scratch(self.out_features * self.in_features).view(self.out_features, self.in_features)
            lib.w4a_group_dequant_avx512(
                self.packed.data_ptr(), self.scales.data_ptr(), self.zeros.data_ptr(), w_buf.data_ptr(),
                int(self.out_features), int(self.in_features), int(self.group_size), n_thr,
            )
            return F.linear(x, w_buf, self.bias)

        w = unpack_w4a_split_nibble_torch(
            self.packed, self.scales, self.zeros, group_size=self.group_size, dtype=x.dtype
        )
        return F.linear(x, w, self.bias)


class RowAsymInt4GroupEmbedding(nn.Module):
    """Asymmetric Affine Q4_1 W4A-G32/G64 Embedding + Fused AVX-512 Full/Shortlist Tied LM Head."""

    def __init__(self, emb: nn.Embedding, group_size: int = 64, use_avx512: bool = True) -> None:
        super().__init__()
        self.num_embeddings = emb.num_embeddings
        self.embedding_dim = emb.embedding_dim
        self.group_size = group_size
        self.use_avx512 = use_avx512

        packed, scales, zeros = pack_w4a_split_nibble(emb.weight, group_size=group_size)
        self.register_buffer("packed", packed)
        self.register_buffer("scales", scales)
        self.register_buffer("zeros", zeros)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        flat_ids = ids.reshape(-1)
        p_sel = self.packed.index_select(0, flat_ids)
        s_sel = self.scales.index_select(0, flat_ids)
        z_sel = self.zeros.index_select(0, flat_ids)
        out = unpack_w4a_split_nibble_torch(p_sel, s_sel, z_sel, group_size=self.group_size, dtype=torch.float32)
        return out.view(*ids.shape, self.embedding_dim)

    def lm_logits(self, h: torch.Tensor, subset_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        lib = _get_w4_lib() if self.use_avx512 else None
        if subset_ids is not None:
            if lib is not None and h.device.type == "cpu" and h.dtype == torch.float32:
                h2 = h.contiguous().view(-1, self.embedding_dim)
                sub = subset_ids.to(dtype=torch.int64).contiguous()
                m, s_len = int(h2.shape[0]), int(sub.shape[0])
                out = torch.empty((m, s_len), dtype=torch.float32)
                lib.w4a_group_gemv_subset_avx512(
                    h2.data_ptr(), self.packed.data_ptr(), self.scales.data_ptr(), self.zeros.data_ptr(),
                    sub.data_ptr(), out.data_ptr(), m, s_len, int(self.embedding_dim),
                    int(self.group_size), int(torch.get_num_threads()),
                )
                return out.view(*h.shape[:-1], s_len)
            p_sel = self.packed.index_select(0, subset_ids)
            s_sel = self.scales.index_select(0, subset_ids)
            z_sel = self.zeros.index_select(0, subset_ids)
            w = unpack_w4a_split_nibble_torch(p_sel, s_sel, z_sel, group_size=self.group_size, dtype=h.dtype)
            return F.linear(h, w)

        if lib is not None and h.device.type == "cpu" and h.dtype == torch.float32:
            h2 = h.contiguous().view(-1, self.embedding_dim)
            m = int(h2.shape[0])
            if m <= 4:
                out = torch.empty((m, self.num_embeddings), dtype=torch.float32)
                lib.w4a_group_gemv_avx512(
                    h2.data_ptr(), self.packed.data_ptr(), self.scales.data_ptr(), self.zeros.data_ptr(),
                    0, out.data_ptr(), m, int(self.num_embeddings), int(self.embedding_dim),
                    int(self.group_size), int(torch.get_num_threads()),
                )
                return out.view(*h.shape[:-1], self.num_embeddings)

        chunks = []
        for s0 in range(0, self.num_embeddings, 8192):
            s1 = min(s0 + 8192, self.num_embeddings)
            w = unpack_w4a_split_nibble_torch(
                self.packed[s0:s1], self.scales[s0:s1], self.zeros[s0:s1], group_size=self.group_size, dtype=h.dtype
            )
            chunks.append(F.linear(h, w))
        return torch.cat(chunks, dim=-1)


def _is_sensitive(full_name: str, keep_attn_w8: bool = False) -> bool:
    for pref in SENSITIVE_MODULE_PREFIXES:
        if full_name == pref or full_name.startswith(pref + "."):
            return True
    if keep_attn_w8 and ".self_attn." in full_name:
        return True
    return False


def _replace_linears_v3(
    module: nn.Module,
    main_factory,
    sensitive_factory,
    group_size: int,
    min_in_features: int = 64,
    keep_attn_w8: bool = False,
    prefix: str = "",
) -> Tuple[int, int]:
    n_main, n_sens = 0, 0
    for name, child in list(module.named_children()):
        full = f"{prefix}.{name}" if prefix else name
        if isinstance(child, nn.Linear):
            if _is_sensitive(full, keep_attn_w8=keep_attn_w8):
                if sensitive_factory is not None and child.in_features >= min_in_features and (child.in_features % 16 == 0):
                    setattr(module, name, sensitive_factory(child))
                    n_sens += 1
            else:
                if child.in_features >= min_in_features and (child.in_features % group_size == 0):
                    setattr(module, name, main_factory(child))
                    n_main += 1
                elif child.in_features >= min_in_features and (child.in_features % 16 == 0):
                    setattr(module, name, WeightOnlyInt8Linear(child))
                    n_sens += 1
        else:
            dm, ds = _replace_linears_v3(
                child, main_factory, sensitive_factory,
                group_size=group_size, min_in_features=min_in_features, keep_attn_w8=keep_attn_w8, prefix=full,
            )
            n_main += dm
            n_sens += ds
    return n_main, n_sens


def quantize_v3_model(
    model: nn.Module,
    mode: str = "w4a_g64",
    quantize_embed: bool = True,
    keep_sensitive_w8: bool = True,
    use_avx512: bool = True,
) -> nn.Module:
    """Quantize a BrowserBrain-v3 or SlowPlanner model in-place for ultra-compact 4-core CPU inference.

    Supported modes:
      - `fp32`: unquantized baseline
      - `w8_pc`: Single-libgomp AVX-512 Per-Channel INT8 Linear + Row-INT8 Embedding
      - `w4_g32`, `w4_g64`, `w4_g32_e8`, `w4_g64_e8`: Symmetric [-7..+7] W4 (ablation)
      - `w4a_g32`, `w4a_g64`: Asymmetric Affine Q4_1 [0..15] W4A (16 full levels, ~2x lower MSE!)
      - `w4a_g32_attn8`, `w4a_g64_attn8`: Looped-Safe Mixed Precision (Asym W4A SwiGLU MLP + W8-PC Attn!)
      - `w4a_g64_e4sym`: Asym W4A-G64 body + Sym W4-G64 embed (fits Qwen3-0.6B strictly under 320 MB!)
    """
    mode = (mode or "fp32").lower().strip()
    if mode == "fp32":
        return model

    if mode == "w8_pc":
        _replace_linears_v3(
            model,
            main_factory=lambda m: WeightOnlyInt8Linear(m, use_avx512=use_avx512),
            sensitive_factory=lambda m: WeightOnlyInt8Linear(m, use_avx512=use_avx512),
            group_size=16,
            min_in_features=64,
        )
        if quantize_embed and hasattr(model, "embed_tokens") and isinstance(model.embed_tokens, nn.Embedding):
            model.embed_tokens = RowInt8Embedding(model.embed_tokens, use_avx512=use_avx512)
        gc.collect()
        return model

    if mode in (
        "w4_g32", "w4_g64", "w4_g32_e8", "w4_g64_e8",
        "w4a_g32", "w4a_g64", "w4a_g32_e8", "w4a_g64_e8",
        "w4a_g32_attn8", "w4a_g64_attn8", "w4a_g64_e4sym",
    ):
        is_asym = mode.startswith("w4a_")
        g = 32 if "g32" in mode else 64
        keep_attn_w8 = mode.endswith("_attn8")
        emb_w8 = mode.endswith("_e8")
        emb_sym = mode.endswith("_e4sym")

        main_fac = (
            (lambda m: WeightOnlyAsymInt4GroupLinear(m, group_size=g, use_avx512=use_avx512))
            if is_asym
            else (lambda m: WeightOnlyInt4GroupLinear(m, group_size=g, use_avx512=use_avx512))
        )
        sens_fac = (
            (lambda m: WeightOnlyInt8Linear(m, use_avx512=use_avx512))
            if (keep_sensitive_w8 or keep_attn_w8)
            else main_fac
        )
        _replace_linears_v3(
            model,
            main_factory=main_fac,
            sensitive_factory=sens_fac,
            group_size=g,
            min_in_features=64,
            keep_attn_w8=keep_attn_w8,
        )
        if quantize_embed and hasattr(model, "embed_tokens") and isinstance(model.embed_tokens, nn.Embedding):
            if emb_w8 or (model.embed_tokens.embedding_dim % 64 != 0 and model.embed_tokens.embedding_dim % 32 != 0):
                model.embed_tokens = RowInt8Embedding(model.embed_tokens, use_avx512=use_avx512)
            else:
                eg = 64 if (model.embed_tokens.embedding_dim % 64 == 0) else 32
                if is_asym and not emb_sym:
                    model.embed_tokens = RowAsymInt4GroupEmbedding(model.embed_tokens, group_size=eg, use_avx512=use_avx512)
                else:
                    model.embed_tokens = RowInt4GroupEmbedding(model.embed_tokens, group_size=eg, use_avx512=use_avx512)
        gc.collect()
        return model

    raise ValueError(f"Unknown v3 quant mode: {mode}")


def model_footprint_bytes(model: nn.Module) -> int:
    """Exact total memory footprint in bytes of all unique parameters and buffers."""
    total = 0
    seen = set()
    for p in model.parameters():
        if id(p) not in seen:
            seen.add(id(p))
            total += p.numel() * p.element_size()
    for b in model.buffers():
        if id(b) not in seen:
            seen.add(id(b))
            total += b.numel() * b.element_size()
    return total


def model_footprint_mb(model: nn.Module) -> float:
    return round(model_footprint_bytes(model) / (1024.0 * 1024.0), 2)


def model_footprint_breakdown(model: nn.Module) -> Dict[str, float]:
    """Component-level memory breakdown in MB (embed, backbone_layers, loops_and_mor, heads_other)."""
    buckets = {"embed_mb": 0, "backbone_layers_mb": 0, "loops_and_mor_mb": 0, "heads_other_mb": 0}
    seen = set()
    for name, t in list(model.named_parameters()) + list(model.named_buffers()):
        if id(t) in seen:
            continue
        seen.add(id(t))
        nbytes = t.numel() * t.element_size()
        if name.startswith("embed_tokens"):
            buckets["embed_mb"] += nbytes
        elif name.startswith("layers.") or name.startswith("norm."):
            buckets["backbone_layers_mb"] += nbytes
        elif any(name.startswith(p) for p in ("entry_gates", "mid_specializers", "mor_routers", "latent_thought")):
            buckets["loops_and_mor_mb"] += nbytes
        else:
            buckets["heads_other_mb"] += nbytes
    out = {k: round(v / (1024.0 * 1024.0), 2) for k, v in buckets.items()}
    out["total_mb"] = round(sum(buckets.values()) / (1024.0 * 1024.0), 2)
    return out
