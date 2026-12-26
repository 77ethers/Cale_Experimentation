"""BB4 v1 Binary Weight Format & Quantizing Exporter (Zero-PyTorch mmap-ready).

Clean, 64-byte-aligned, read-only `mmap()`-able binary format for on-device CPU/phone
inference supporting Dense Qwen3 / Qwen2.5 AND Sparse Mixture-of-Experts (MoE) models:

Weight formats (`qtype`):
  - `BB4_F32    (0)`: raw float32 (1D norms, optional QKV biases, tiny MoE routers)
  - `BB4_Q8_G32 (1)`: per-32 symmetric int8 [-127..127] + fp16 scales (8.50 bits/param)
  - `BB4_Q4_G32 (2)`: per-32 split-nibble uint4 [1..15] (w = (u-8)*s) + fp16 scales (4.50 bits/param)
  - `BB4_Q4_G64 (3)`: per-64 split-nibble uint4 [1..15] (w = (u-8)*s) + fp16 scales (4.25 bits/param)
  - `BB4_Q3_G32 (4)`: per-32 bit-packed uint3 [1..7] (w = (u-4)*s) + fp16 scales (3.50 bits/param)
                      Layout per 32-weight block (12 data bytes, then fp16 scales at row end):
                        bytes[0..7]: low 2 bits packed split-lane:
                          byte[j] = (u[j]&3) | ((u[j+8]&3)<<2) | ((u[j+16]&3)<<4) | ((u[j+24]&3)<<6)
                        bytes[8..11]: little-endian uint32 bitmask of bit-2:
                          bit k = (u[k] >> 2) & 1   (direct __mmask32 load on AVX-512BW!)

Every matrix row has contiguous data bytes followed by contiguous IEEE-754 fp16 scales,
allowing zero-allocation streaming, exact integer dot products (`sum(u*x_q) - offset*sum(x_q)`),
and direct `mmap()` with zero runtime deserialization or PyTorch dependency.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np

BB4_MAGIC = b"BB4\x00"
BB4_VERSION = 1

BB4_F32 = 0
BB4_Q8_G32 = 1
BB4_Q4_G32 = 2
BB4_Q4_G64 = 3
BB4_Q3_G32 = 4

QTYPE_NAMES = {
    BB4_F32: "f32",
    BB4_Q8_G32: "q8_g32",
    BB4_Q4_G32: "q4_g32",
    BB4_Q4_G64: "q4_g64",
    BB4_Q3_G32: "q3_g32",
}
NAME_TO_QTYPE = {v: k for k, v in QTYPE_NAMES.items()}

# Header flags
BB4_FLAG_QK_NORM = 1 << 0
BB4_FLAG_ATTN_BIAS = 1 << 1
BB4_FLAG_TIED_EMBED = 1 << 2
BB4_FLAG_IS_MOE = 1 << 3

# Fixed 128-byte header:
# 4s magic (4), 12I core ints (48), 2f floats (8), 9I flags/moe/reserved (36), 4Q u64 offsets (32) = 128B
HEADER_STRUCT = struct.Struct("<4s12I2f9I4Q")
assert HEADER_STRUCT.size == 128, f"Expected 128B header, got {HEADER_STRUCT.size}"

# Fixed 48-byte TOC entry per tensor:
# Q name_hash (FNV-1a 64-bit), Q data_offset, Q data_nbytes, I rows, I cols, I qtype, I flags, Q reserved
TOC_ENTRY_STRUCT = struct.Struct("<QQQIIIIQ")
assert TOC_ENTRY_STRUCT.size == 48, f"Expected 48B TOC entry, got {TOC_ENTRY_STRUCT.size}"


def fnv1a_64(name: str) -> int:
    """Deterministic 64-bit FNV-1a hash matching C++ `bb4_fnv1a_64`."""
    h = 0xCBF29CE484222325
    for b in name.encode("utf-8"):
        h ^= b
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def align64(n: int) -> int:
    return (n + 63) & ~63


def row_bytes_for_qtype(cols: int, qtype: int) -> int:
    if qtype == BB4_F32:
        return cols * 4
    if qtype == BB4_Q8_G32:
        if cols % 32 != 0:
            raise ValueError(f"Q8_G32 requires cols % 32 == 0, got {cols}")
        return cols + (cols // 32) * 2
    if qtype == BB4_Q4_G32:
        if cols % 32 != 0:
            raise ValueError(f"Q4_G32 requires cols % 32 == 0, got {cols}")
        return (cols // 2) + (cols // 32) * 2
    if qtype == BB4_Q4_G64:
        if cols % 64 != 0:
            raise ValueError(f"Q4_G64 requires cols % 64 == 0, got {cols}")
        return (cols // 2) + (cols // 64) * 2
    if qtype == BB4_Q3_G32:
        if cols % 32 != 0:
            raise ValueError(f"Q3_G32 requires cols % 32 == 0, got {cols}")
        return (cols // 32) * 12 + (cols // 32) * 2
    raise ValueError(f"Unknown qtype: {qtype}")


def quantize_rows_np(w: np.ndarray, qtype: int, chunk_rows: int = 2048) -> bytes:
    """Fast chunked NumPy quantization of 2D/1D float tensor into exact BB4 row layout.

    Processes `chunk_rows` rows at a time so even 152K-row embeddings quantize in <300 MB RAM!
    """
    arr = np.ascontiguousarray(w, dtype=np.float32)
    if qtype == BB4_F32:
        return arr.tobytes()
    if arr.ndim != 2:
        raise ValueError(f"Quantized qtype={qtype} requires 2D matrix, got shape {arr.shape}")
    rows, cols = arr.shape
    rb = row_bytes_for_qtype(cols, qtype)
    out = bytearray(rows * rb)

    for r0 in range(0, rows, chunk_rows):
        r1 = min(rows, r0 + chunk_rows)
        sub = arr[r0:r1]  # [B, cols]
        bsz = r1 - r0

        if qtype == BB4_Q8_G32:
            ng = cols // 32
            blk = sub.reshape(bsz, ng, 32)
            amax = np.max(np.abs(blk), axis=2)  # [B, ng]
            scales = np.where(amax > 0.0, amax / 127.0, 1.0).astype(np.float16)
            scales_f32 = scales.astype(np.float32)
            inv = np.where(amax > 0.0, 1.0 / np.maximum(scales_f32, 1e-12), 0.0)
            q = np.clip(np.rint(blk * inv[:, :, None]), -127, 127).astype(np.int8).reshape(bsz, cols)
            s_bytes = scales.view(np.uint8).reshape(bsz, ng * 2)
            packed = np.concatenate([q.view(np.uint8), s_bytes], axis=1)
            out[r0 * rb : r1 * rb] = packed.tobytes()

        elif qtype in (BB4_Q4_G32, BB4_Q4_G64):
            gs = 32 if qtype == BB4_Q4_G32 else 64
            ng = cols // gs
            blk = sub.reshape(bsz, ng, gs)
            amax = np.max(np.abs(blk), axis=2)  # [B, ng]
            scales = np.where(amax > 0.0, amax / 7.0, 1.0).astype(np.float16)
            scales_f32 = scales.astype(np.float32)
            inv = np.where(amax > 0.0, 1.0 / np.maximum(scales_f32, 1e-12), 0.0)
            # Symmetric q in [-7, 7] -> unsigned u in [1, 15], zero at u = 8
            u = (np.clip(np.rint(blk * inv[:, :, None]), -7, 7).astype(np.int32) + 8).astype(np.uint8)
            # Pack EVERY 32-weight sub-block with split-nibble: byte[j] = u[j] | (u[j+16] << 4)
            u32 = u.reshape(bsz, cols // 32, 32)
            p_bytes = (u32[:, :, :16] | (u32[:, :, 16:] << 4)).reshape(bsz, cols // 2)
            s_bytes = scales.view(np.uint8).reshape(bsz, ng * 2)
            packed = np.concatenate([p_bytes, s_bytes], axis=1)
            out[r0 * rb : r1 * rb] = packed.tobytes()

        elif qtype == BB4_Q3_G32:
            ng = cols // 32
            blk = sub.reshape(bsz, ng, 32)
            amax = np.max(np.abs(blk), axis=2)  # [B, ng]
            # Symmetric q in [-3, 3] -> unsigned u in [1, 7], zero at u = 4
            scales = np.where(amax > 0.0, amax / 3.0, 1.0).astype(np.float16)
            scales_f32 = scales.astype(np.float32)
            inv = np.where(amax > 0.0, 1.0 / np.maximum(scales_f32, 1e-12), 0.0)
            u = (np.clip(np.rint(blk * inv[:, :, None]), -3, 3).astype(np.int32) + 4).astype(np.uint8)
            # Low 2 bits: 8 bytes split-lane (j, j+8, j+16, j+24)
            lo = u & 0x03
            lo_packed = (
                lo[:, :, 0:8]
                | (lo[:, :, 8:16] << 2)
                | (lo[:, :, 16:24] << 4)
                | (lo[:, :, 24:32] << 6)
            ).astype(np.uint8)  # [B, ng, 8]
            # High 1 bit (bit 2): 4 bytes little-endian uint32 bitmask (bit k = (u[k] >> 2) & 1)
            hi = (u >> 2) & 0x01  # [B, ng, 32]
            hi_bytes = np.packbits(hi, axis=2, bitorder="little")  # [B, ng, 4]
            blk_bytes = np.concatenate([lo_packed, hi_bytes], axis=2).reshape(bsz, ng * 12)
            s_bytes = scales.view(np.uint8).reshape(bsz, ng * 2)
            packed = np.concatenate([blk_bytes, s_bytes], axis=1)
            out[r0 * rb : r1 * rb] = packed.tobytes()

        else:
            raise ValueError(f"Unsupported qtype {qtype}")

    return bytes(out)


def dequantize_rows_np(raw: bytes, rows: int, cols: int, qtype: int) -> np.ndarray:
    """Exact reference NumPy dequantizer matching C++ kernel decoding (for parity tests)."""
    if qtype == BB4_F32:
        return np.frombuffer(raw, dtype=np.float32).reshape(rows, cols).copy()
    rb = row_bytes_for_qtype(cols, qtype)
    buf = np.frombuffer(raw, dtype=np.uint8).reshape(rows, rb)

    if qtype == BB4_Q8_G32:
        ng = cols // 32
        q = buf[:, :cols].view(np.int8).reshape(rows, ng, 32).astype(np.float32)
        s = np.ascontiguousarray(buf[:, cols:]).view(np.float16).reshape(rows, ng, 1).astype(np.float32)
        return (q * s).reshape(rows, cols)

    if qtype in (BB4_Q4_G32, BB4_Q4_G64):
        gs = 32 if qtype == BB4_Q4_G32 else 64
        ng = cols // gs
        p = buf[:, : cols // 2].reshape(rows, cols // 32, 16)
        lo = (p & 0x0F).astype(np.float32) - 8.0
        hi = ((p >> 4) & 0x0F).astype(np.float32) - 8.0
        q = np.concatenate([lo, hi], axis=2).reshape(rows, ng, gs)
        s = np.ascontiguousarray(buf[:, cols // 2 :]).view(np.float16).reshape(rows, ng, 1).astype(np.float32)
        return (q * s).reshape(rows, cols)

    if qtype == BB4_Q3_G32:
        ng = cols // 32
        d = buf[:, : ng * 12].reshape(rows, ng, 12)
        lo_p = d[:, :, :8]
        hi_p = d[:, :, 8:12]
        lo0 = lo_p & 0x03
        lo1 = (lo_p >> 2) & 0x03
        lo2 = (lo_p >> 4) & 0x03
        lo3 = (lo_p >> 6) & 0x03
        lo = np.concatenate([lo0, lo1, lo2, lo3], axis=2)  # [rows, ng, 32]
        hi = np.unpackbits(hi_p, axis=2, bitorder="little")  # [rows, ng, 32]
        q = (lo | (hi << 2)).astype(np.float32) - 4.0
        s = np.ascontiguousarray(buf[:, ng * 12 :]).view(np.float16).reshape(rows, ng, 1).astype(np.float32)
        return (q * s).reshape(rows, cols)

    raise ValueError(f"Unsupported qtype {qtype}")


def write_bb4_file(
    out_path: str | Path,
    cfg: Dict[str, Any],
    tensors: List[Tuple[str, np.ndarray, int]],
) -> Dict[str, Any]:
    """Write a complete 64-byte-aligned `.bb4` file atomically.

    `tensors` is a list of `(canonical_name, np_array_fp32, qtype)`.
    """
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_suffix(out_p.suffix + ".tmp")

    n_tensors = len(tensors)
    seen_hashes: Dict[int, str] = {}
    for name, _, _ in tensors:
        h = fnv1a_64(name)
        if h in seen_hashes:
            raise ValueError(f"FNV-1a hash collision between {seen_hashes[h]!r} and {name!r}")
        seen_hashes[h] = name

    toc_offset = align64(HEADER_STRUCT.size)  # 128
    data_offset = align64(toc_offset + n_tensors * TOC_ENTRY_STRUCT.size)

    flags = 0
    if cfg.get("qk_norm", True):
        flags |= BB4_FLAG_QK_NORM
    if cfg.get("attn_bias", False):
        flags |= BB4_FLAG_ATTN_BIAS
    if cfg.get("tie_word_embeddings", True):
        flags |= BB4_FLAG_TIED_EMBED
    n_experts = int(cfg.get("n_experts", 0) or 0)
    top_k = int(cfg.get("top_k", 0) or 0)
    moe_inter = int(cfg.get("moe_intermediate_size", 0) or 0)
    if n_experts > 0:
        flags |= BB4_FLAG_IS_MOE

    toc_entries: List[bytes] = []
    cur_off = data_offset
    bytes_by_qtype: Dict[str, int] = {}

    with open(tmp_p, "wb") as f:
        # Reserve header + TOC space
        f.write(b"\x00" * data_offset)
        for name, arr, qtype in tensors:
            if arr.ndim == 1:
                rows, cols = 1, int(arr.shape[0])
            elif arr.ndim == 2:
                rows, cols = int(arr.shape[0]), int(arr.shape[1])
            else:
                raise ValueError(f"Tensor {name} has unsupported ndim={arr.ndim}")

            raw = quantize_rows_np(arr, qtype)
            pad = align64(len(raw)) - len(raw)
            f.write(raw)
            if pad:
                f.write(b"\x00" * pad)

            toc_entries.append(
                TOC_ENTRY_STRUCT.pack(
                    fnv1a_64(name),
                    cur_off,
                    len(raw),
                    rows,
                    cols,
                    qtype,
                    0,
                    0,
                )
            )
            cur_off += len(raw) + pad
            qname = QTYPE_NAMES[qtype]
            bytes_by_qtype[qname] = bytes_by_qtype.get(qname, 0) + len(raw)

        file_size = cur_off
        hdr = HEADER_STRUCT.pack(
            BB4_MAGIC,
            BB4_VERSION,
            int(cfg["vocab_size"]),
            int(cfg["d_model"]),
            int(cfg["intermediate_size"]),
            int(cfg["n_layers"]),
            int(cfg["n_heads"]),
            int(cfg["n_kv_heads"]),
            int(cfg["head_dim"]),
            int(cfg.get("max_seq_len", 2048)),
            int(cfg.get("eos_id_0", 151645)),
            int(cfg.get("eos_id_1", 151643)),
            int(cfg.get("think_close_id", 151668)),
            float(cfg.get("rms_norm_eps", 1e-6)),
            float(cfg.get("rope_theta", 1_000_000.0)),
            flags,
            n_experts,
            top_k,
            moe_inter,
            n_tensors,
            0,
            0,
            0,
            0,
            toc_offset,
            data_offset,
            file_size,
            0,
        )
        f.seek(0)
        f.write(hdr)
        f.seek(toc_offset)
        for ent in toc_entries:
            f.write(ent)

    os.replace(tmp_p, out_p)
    return {
        "out_path": str(out_p),
        "file_bytes": file_size,
        "file_mb": round(file_size / (1024.0 * 1024.0), 2),
        "n_tensors": n_tensors,
        "bytes_by_qtype_mb": {k: round(v / (1024.0 * 1024.0), 2) for k, v in bytes_by_qtype.items()},
        "flags": flags,
        "n_experts": n_experts,
        "top_k": top_k,
    }


def _select_qtype_for_tensor(
    name: str,
    shape: Tuple[int, ...],
    layer_qtype: int,
    embed_qtype: int,
    attn_qtype: Optional[int] = None,
) -> int:
    if len(shape) == 1:
        return BB4_F32
    if name.endswith("router.weight") or ".gate.weight" in name:
        return BB4_F32
    if name in ("embed_tokens.weight", "lm_head.weight"):
        return embed_qtype
    if attn_qtype is not None and ".self_attn." in name:
        return attn_qtype
    return layer_qtype


def write_bb4_from_state_dict(
    out_path: str | Path,
    cfg: Dict[str, Any],
    sd: Dict[str, Any],
    layer_quant: str = "q4_g64",
    embed_quant: str = "q4_g64",
    attn_quant: str = "",
) -> Dict[str, Any]:
    """Stream-write a PyTorch state_dict directly to `.bb4` one tensor at a time (ultra-low RAM!)."""
    import torch

    t0 = time.perf_counter()
    layer_qt = NAME_TO_QTYPE[layer_quant.lower().strip()]
    embed_qt = NAME_TO_QTYPE[embed_quant.lower().strip()]
    attn_qt = NAME_TO_QTYPE[attn_quant.lower().strip()] if attn_quant.strip() else None

    tie_embed = bool(cfg.get("tie_word_embeddings", True))
    plan: List[Tuple[str, str, Tuple[int, ...], int]] = []
    seen_hashes: Dict[int, str] = {}
    for raw_k, v in sd.items():
        if not torch.is_tensor(v):
            continue
        nk = raw_k[6:] if raw_k.startswith("model.") else raw_k
        if nk == "lm_head.weight" and tie_embed:
            continue
        if nk in ("rope_cos", "rope_sin"):
            continue
        shape = tuple(int(x) for x in v.shape)
        qt = _select_qtype_for_tensor(nk, shape, layer_qt, embed_qt, attn_qt)
        if qt == BB4_Q4_G64 and len(shape) == 2 and (shape[1] % 64 != 0):
            qt = BB4_Q4_G32
        h = fnv1a_64(nk)
        if h in seen_hashes:
            raise ValueError(f"FNV-1a hash collision between {seen_hashes[h]!r} and {nk!r}")
        seen_hashes[h] = nk
        plan.append((raw_k, nk, shape, qt))

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_suffix(out_p.suffix + ".tmp")

    n_tensors = len(plan)
    toc_offset = align64(HEADER_STRUCT.size)
    data_offset = align64(toc_offset + n_tensors * TOC_ENTRY_STRUCT.size)

    flags = 0
    if cfg.get("qk_norm", True):
        flags |= BB4_FLAG_QK_NORM
    if cfg.get("attn_bias", False):
        flags |= BB4_FLAG_ATTN_BIAS
    if tie_embed:
        flags |= BB4_FLAG_TIED_EMBED
    n_experts = int(cfg.get("n_experts", 0) or 0)
    top_k = int(cfg.get("top_k", 0) or 0)
    moe_inter = int(cfg.get("moe_intermediate_size", 0) or 0)
    if n_experts > 0:
        flags |= BB4_FLAG_IS_MOE

    toc_entries: List[bytes] = []
    cur_off = data_offset
    bytes_by_qtype: Dict[str, int] = {}

    with open(tmp_p, "wb") as f:
        f.write(b"\x00" * data_offset)
        for raw_k, nk, shape, qt in plan:
            arr = sd[raw_k].detach().to(torch.float32).cpu().numpy()
            rows, cols = (1, shape[0]) if len(shape) == 1 else (shape[0], shape[1])
            raw = quantize_rows_np(arr, qt)
            del arr
            pad = align64(len(raw)) - len(raw)
            f.write(raw)
            if pad:
                f.write(b"\x00" * pad)
            toc_entries.append(TOC_ENTRY_STRUCT.pack(fnv1a_64(nk), cur_off, len(raw), rows, cols, qt, 0, 0))
            cur_off += len(raw) + pad
            qname = QTYPE_NAMES[qt]
            bytes_by_qtype[qname] = bytes_by_qtype.get(qname, 0) + len(raw)

        file_size = cur_off
        hdr = HEADER_STRUCT.pack(
            BB4_MAGIC, BB4_VERSION,
            int(cfg["vocab_size"]), int(cfg["d_model"]), int(cfg["intermediate_size"]),
            int(cfg["n_layers"]), int(cfg["n_heads"]), int(cfg["n_kv_heads"]), int(cfg["head_dim"]),
            int(cfg.get("max_seq_len", 2048)),
            int(cfg.get("eos_id", 151645)), int(cfg.get("pad_id", 151643)), int(cfg.get("think_close_id", 151668)),
            float(cfg.get("rms_norm_eps", 1e-6)), float(cfg.get("rope_theta", 1_000_000.0)),
            flags, n_experts, top_k, moe_inter, n_tensors,
            0, 0, 0, 0,
            toc_offset, data_offset, file_size, 0,
        )
        f.seek(0)
        f.write(hdr)
        f.seek(toc_offset)
        for ent in toc_entries:
            f.write(ent)

    os.replace(tmp_p, out_p)
    return {
        "out_path": str(out_p),
        "file_bytes": file_size,
        "file_mb": round(file_size / (1024.0 * 1024.0), 2),
        "n_tensors": n_tensors,
        "n_experts": n_experts,
        "top_k": top_k,
        "layer_quant": layer_quant,
        "embed_quant": embed_quant,
        "bytes_by_qtype_mb": {k: round(v / (1024.0 * 1024.0), 2) for k, v in bytes_by_qtype.items()},
        "export_s": round(time.perf_counter() - t0, 2),
    }


def export_v4_checkpoint_to_bb4(
    ckpt_path: str,
    out_path: str,
    layer_quant: str = "q4_g64",
    embed_quant: str = "q4_g64",
    attn_quant: str = "",
) -> Dict[str, Any]:
    """Export any saved `BrowserBrain-v4` / `BrowserBrain-v5` (dense OR MoE) `.pt` checkpoint to `.bb4`."""
    import torch

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = dict(ckpt["config"])

    # Support lightweight LoRA adapter checkpoints too by merging on the fly!
    if ckpt.get("format") == "v4_lora_adapter":
        from research.browser150m.model_v3.v4_think_agent import V4QwenCausalLM, V4QwenConfig

        mcfg = V4QwenConfig(**cfg)
        model = V4QwenCausalLM(mcfg).eval()
        model.load_pretrained_hf()
        model.apply_lora_adapter_merged(ckpt["lora_state_dict"], ckpt["lora_alpha"], ckpt["lora_r"])
        sd = model.state_dict()
        del model
    else:
        sd = ckpt["model_state_dict"]

    meta = write_bb4_from_state_dict(
        out_path=out_path,
        cfg=cfg,
        sd=sd,
        layer_quant=layer_quant,
        embed_quant=embed_quant,
        attn_quant=attn_quant,
    )
    del ckpt, sd
    meta["source_ckpt"] = str(ckpt_path)
    return meta


def export_hf_model_to_bb4(
    hf_repo_or_dir: str,
    out_path: str,
    layer_quant: str = "q4_g64",
    embed_quant: str = "q4_g64",
    attn_quant: str = "",
    cache_root: str = "research/browser150m/models",
    max_seq_len: int = 2048,
) -> Dict[str, Any]:
    """Stream-export any HF Qwen3 / Qwen2.5 safetensors repo directly to `.bb4` with low RAM."""
    import torch
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open

    t0 = time.perf_counter()
    layer_qt = NAME_TO_QTYPE[layer_quant.lower().strip()]
    embed_qt = NAME_TO_QTYPE[embed_quant.lower().strip()]
    attn_qt = NAME_TO_QTYPE[attn_quant.lower().strip()] if attn_quant.strip() else None

    p = Path(hf_repo_or_dir)
    if p.is_dir():
        local_dir = p
    else:
        slug = hf_repo_or_dir.lower().replace("/", "__")
        local_dir = Path(cache_root) / slug
        local_dir.mkdir(parents=True, exist_ok=True)
        for fname in ("config.json", "tokenizer.json"):
            if not (local_dir / fname).is_file():
                hf_hub_download(repo_id=hf_repo_or_dir, filename=fname, local_dir=str(local_dir))
        if not (local_dir / "model.safetensors").is_file() and not (local_dir / "model.safetensors.index.json").is_file():
            try:
                hf_hub_download(repo_id=hf_repo_or_dir, filename="model.safetensors", local_dir=str(local_dir))
            except Exception:
                hf_hub_download(repo_id=hf_repo_or_dir, filename="model.safetensors.index.json", local_dir=str(local_dir))
        if (local_dir / "model.safetensors.index.json").is_file():
            idx = json.loads((local_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
            for sf in sorted(set(idx["weight_map"].values())):
                if not (local_dir / sf).is_file():
                    hf_hub_download(repo_id=hf_repo_or_dir, filename=sf, local_dir=str(local_dir))

    hf_cfg = json.loads((local_dir / "config.json").read_text(encoding="utf-8"))
    model_type = str(hf_cfg.get("model_type", "qwen3")).lower()
    cfg = {
        "vocab_size": int(hf_cfg["vocab_size"]),
        "d_model": int(hf_cfg["hidden_size"]),
        "intermediate_size": int(hf_cfg["intermediate_size"]),
        "n_layers": int(hf_cfg["num_hidden_layers"]),
        "n_heads": int(hf_cfg["num_attention_heads"]),
        "n_kv_heads": int(hf_cfg.get("num_key_value_heads", hf_cfg["num_attention_heads"])),
        "head_dim": int(hf_cfg.get("head_dim", int(hf_cfg["hidden_size"]) // int(hf_cfg["num_attention_heads"]))),
        "rms_norm_eps": float(hf_cfg.get("rms_norm_eps", 1e-6)),
        "rope_theta": float(hf_cfg.get("rope_theta", 1_000_000.0)),
        "max_seq_len": int(max_seq_len),
        "qk_norm": model_type == "qwen3",
        "attn_bias": bool(hf_cfg.get("attention_bias", model_type == "qwen2")),
        "tie_word_embeddings": bool(hf_cfg.get("tie_word_embeddings", True)),
        "n_experts": int(hf_cfg.get("num_experts", 0) or 0),
        "top_k": int(hf_cfg.get("num_experts_per_tok", 0) or 0),
        "moe_intermediate_size": int(hf_cfg.get("moe_intermediate_size", 0) or 0),
    }

    if (local_dir / "model.safetensors").is_file():
        shards = [local_dir / "model.safetensors"]
    else:
        idx = json.loads((local_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
        shards = [local_dir / sf for sf in sorted(set(idx["weight_map"].values()))]

    # Stream one tensor at a time directly into output file (never holds full BF16 model in RAM!)
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_suffix(out_p.suffix + ".tmp")

    # Pass 1: discover tensor keys & shapes
    entries_plan: List[Tuple[Path, str, str, Tuple[int, ...], int]] = []
    seen_names: set[str] = set()
    for sp in shards:
        with safe_open(str(sp), framework="pt", device="cpu") as sf:
            for k in sf.keys():
                nk = k[6:] if k.startswith("model.") else k
                if nk == "lm_head.weight" and cfg["tie_word_embeddings"]:
                    continue
                if nk in seen_names:
                    continue
                seen_names.add(nk)
                sl = sf.get_slice(k)
                shape = tuple(int(x) for x in sl.get_shape())
                qt = _select_qtype_for_tensor(nk, shape, layer_qt, embed_qt, attn_qt)
                if qt == BB4_Q4_G64 and len(shape) == 2 and (shape[1] % 64 != 0):
                    qt = BB4_Q4_G32
                entries_plan.append((sp, k, nk, shape, qt))

    n_tensors = len(entries_plan)
    toc_offset = align64(HEADER_STRUCT.size)
    data_offset = align64(toc_offset + n_tensors * TOC_ENTRY_STRUCT.size)
    flags = 0
    if cfg["qk_norm"]:
        flags |= BB4_FLAG_QK_NORM
    if cfg["attn_bias"]:
        flags |= BB4_FLAG_ATTN_BIAS
    if cfg["tie_word_embeddings"]:
        flags |= BB4_FLAG_TIED_EMBED
    if cfg["n_experts"] > 0:
        flags |= BB4_FLAG_IS_MOE

    toc_entries: List[bytes] = []
    cur_off = data_offset
    bytes_by_qtype: Dict[str, int] = {}

    with open(tmp_p, "wb") as f:
        f.write(b"\x00" * data_offset)
        for sp, raw_k, nk, shape, qt in entries_plan:
            with safe_open(str(sp), framework="pt", device="cpu") as sf:
                t = sf.get_tensor(raw_k).to(torch.float32).numpy()
            rows, cols = (1, shape[0]) if len(shape) == 1 else (shape[0], shape[1])
            raw = quantize_rows_np(t, qt)
            del t
            pad = align64(len(raw)) - len(raw)
            f.write(raw)
            if pad:
                f.write(b"\x00" * pad)
            toc_entries.append(TOC_ENTRY_STRUCT.pack(fnv1a_64(nk), cur_off, len(raw), rows, cols, qt, 0, 0))
            cur_off += len(raw) + pad
            qname = QTYPE_NAMES[qt]
            bytes_by_qtype[qname] = bytes_by_qtype.get(qname, 0) + len(raw)

        file_size = cur_off
        hdr = HEADER_STRUCT.pack(
            BB4_MAGIC, BB4_VERSION,
            cfg["vocab_size"], cfg["d_model"], cfg["intermediate_size"],
            cfg["n_layers"], cfg["n_heads"], cfg["n_kv_heads"], cfg["head_dim"],
            cfg["max_seq_len"], 151645, 151643, 151668,
            cfg["rms_norm_eps"], cfg["rope_theta"],
            flags, cfg["n_experts"], cfg["top_k"], cfg["moe_intermediate_size"],
            n_tensors, 0, 0, 0, 0,
            toc_offset, data_offset, file_size, 0,
        )
        f.seek(0)
        f.write(hdr)
        f.seek(toc_offset)
        for ent in toc_entries:
            f.write(ent)

    os.replace(tmp_p, out_p)
    return {
        "out_path": str(out_p),
        "file_bytes": file_size,
        "file_mb": round(file_size / (1024.0 * 1024.0), 2),
        "n_tensors": n_tensors,
        "bytes_by_qtype_mb": {k: round(v / (1024.0 * 1024.0), 2) for k, v in bytes_by_qtype.items()},
        "export_s": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Export V4/V5 .pt checkpoint or HF repo to zero-PyTorch .bb4 binary.")
    ap.add_argument("--ckpt", default="", help="Path to V4/V5 .pt checkpoint")
    ap.add_argument("--hf", default="", help="HF repo ID or local safetensors directory")
    ap.add_argument("--out", required=True, help="Destination .bb4 path")
    ap.add_argument("--layer-quant", default="q4_g64", choices=["q4_g64", "q4_g32", "q3_g32", "q8_g32", "f32"])
    ap.add_argument("--embed-quant", default="q4_g64", choices=["q4_g64", "q4_g32", "q3_g32", "q8_g32", "f32"])
    ap.add_argument("--attn-quant", default="", help="Optional override for attention projections (e.g. q4_g32 or q8_g32)")
    args = ap.parse_args()

    if args.ckpt:
        meta = export_v4_checkpoint_to_bb4(args.ckpt, args.out, args.layer_quant, args.embed_quant, args.attn_quant)
    elif args.hf:
        meta = export_hf_model_to_bb4(args.hf, args.out, args.layer_quant, args.embed_quant, args.attn_quant)
    else:
        raise SystemExit("Provide either --ckpt or --hf")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
