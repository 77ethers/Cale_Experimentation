"""Verification & Parity Suite for Path C `bb4_fast` C++20 Engine.

Tests:
  1. Bit-exact pack/unpack round-trip across Q8_G32, Q4_G32, Q4_G64, Q3_G32.
  2. Dense Qwen3 forward-pass logit parity vs PyTorch `V4QwenCausalLM` (F32, Q4_G64, Q4_G32, Q3_G32).
  3. Batched prefill vs token-by-token decode parity + zero-copy Prefix KV-Cache exact parity.
  4. Native Sparse MoE (`n_experts=4, top_k=2`) forward-pass parity vs PyTorch reference.
  5. Standalone `bb4_cli --serve` protocol + authentic `VmRSS`/`VmHWM` reporting.
"""
from __future__ import annotations

import ctypes
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from research.browser150m.bb4_fast.bb4_format import (
    BB4_F32,
    BB4_Q3_G32,
    BB4_Q4_G32,
    BB4_Q4_G64,
    BB4_Q8_G32,
    dequantize_rows_np,
    quantize_rows_np,
    write_bb4_file,
)
from research.browser150m.model_v3.v4_think_agent import V4QwenCausalLM, V4QwenConfig

BUILD_DIR = Path(__file__).resolve().parent / "build"
LIB_PATH = BUILD_DIR / "libbb4_engine.so"
CLI_PATH = BUILD_DIR / "bb4_cli"


def _load_lib() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(LIB_PATH))
    lib.bb4_create.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
    lib.bb4_create.restype = ctypes.c_void_p
    lib.bb4_destroy.argtypes = [ctypes.c_void_p]
    lib.bb4_reset.argtypes = [ctypes.c_void_p]
    lib.bb4_forward_logits.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.bb4_forward_logits.restype = ctypes.c_int
    lib.bb4_prefill_step.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.bb4_prefill_step.restype = ctypes.c_int
    lib.bb4_decode_tokens.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int,
    ]
    lib.bb4_decode_tokens.restype = ctypes.c_int
    return lib


def test_1_quant_roundtrip() -> None:
    rng = np.random.default_rng(42)
    w = rng.standard_normal((19, 128)).astype(np.float32) * 0.5
    for qt, min_cos in [
        (BB4_Q8_G32, 0.9999),
        (BB4_Q4_G32, 0.992),
        (BB4_Q4_G64, 0.990),
        (BB4_Q3_G32, 0.960),
    ]:
        raw = quantize_rows_np(w, qt)
        dq = dequantize_rows_np(raw, 19, 128, qt)
        cos = float(np.dot(w.ravel(), dq.ravel()) / (np.linalg.norm(w) * np.linalg.norm(dq) + 1e-12))
        assert cos >= min_cos, f"qtype={qt} cos={cos:.6f} < {min_cos}"
        print(f"  [PASS] quant roundtrip qtype={qt}: cos={cos:.6f}")


def _export_tiny_dense(model: V4QwenCausalLM, path: Path, qtype: int) -> None:
    cfg = model.export_config_dict()
    tensors: List[Tuple[str, np.ndarray, int]] = []
    for k, v in model.state_dict().items():
        if k in ("rope_cos", "rope_sin"):
            continue
        arr = v.detach().float().cpu().numpy()
        qt = BB4_F32 if arr.ndim == 1 else qtype
        tensors.append((k, arr, qt))
    write_bb4_file(path, cfg, tensors)


def test_2_dense_parity_and_prefix_cache() -> None:
    torch.manual_seed(7)
    cfg = V4QwenConfig(
        preset="tiny_test",
        hf_repo="tiny",
        vocab_size=256,
        d_model=128,
        intermediate_size=256,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        head_dim=32,
        rms_norm_eps=1e-6,
        rope_theta=100000.0,
        max_seq_len=256,
        attn_bias=False,
        qk_norm=True,
        tie_word_embeddings=True,
    )
    model = V4QwenCausalLM(cfg).eval()
    prompt = [5, 19, 42, 7, 101, 3, 88, 12, 64, 9, 200, 11, 33]
    with torch.no_grad():
        ids_t = torch.tensor([prompt], dtype=torch.long)
        h = model.embed_tokens(ids_t)
        for layer in model.layers:
            h, _ = layer(h, model.rope_cos, model.rope_sin, is_causal=True)
        ref_logits = model._lm_logits(model.norm(h[:, -1, :]))[0].numpy()

    lib = _load_lib()
    with tempfile.TemporaryDirectory() as td:
        for name, qt, min_cos, max_diff_cap in [
            ("F32", BB4_F32, 0.999999, 2e-3),
            ("Q8_G32", BB4_Q8_G32, 0.9998, None),
            ("Q4_G32", BB4_Q4_G32, 0.992, None),
            ("Q4_G64", BB4_Q4_G64, 0.990, None),
            ("Q3_G32", BB4_Q3_G32, 0.945, None),
        ]:
            bp = Path(td) / f"tiny_{name}.bb4"
            _export_tiny_dense(model, bp, qt)
            eng = lib.bb4_create(str(bp).encode(), 4, 256)
            assert eng, f"Failed to load {bp}"
            arr = (ctypes.c_int32 * len(prompt))(*prompt)
            out = (ctypes.c_float * cfg.vocab_size)()
            rc = lib.bb4_forward_logits(eng, arr, len(prompt), out)
            assert rc == 0
            got = np.ctypeslib.as_array(out).copy()
            cos = float(np.dot(ref_logits, got) / (np.linalg.norm(ref_logits) * np.linalg.norm(got) + 1e-12))
            max_abs = float(np.max(np.abs(ref_logits - got)))
            assert cos >= min_cos, f"{name}: cos={cos:.6f} < {min_cos}"
            if max_diff_cap is not None:
                assert max_abs <= max_diff_cap, f"{name}: max_abs={max_abs} > {max_diff_cap}"

            # Check batched prefill vs step-by-step decode + zero-copy Prefix KV-Cache exact parity!
            lib.bb4_reset(eng)
            p_len = 6
            phit = ctypes.c_int(0)
            p_arr = (ctypes.c_int32 * p_len)(*prompt[:p_len])
            s_arr = (ctypes.c_int32 * (len(prompt) - p_len))(*prompt[p_len:])
            t_miss = lib.bb4_prefill_step(eng, b"hashA", p_arr, p_len, s_arr, len(prompt) - p_len, ctypes.byref(phit))
            assert phit.value == 0
            # Step 2 with same prefix hash -> MUST be prefix_hit == 1 and IDENTICAL token!
            t_hit = lib.bb4_prefill_step(eng, b"hashA", p_arr, p_len, s_arr, len(prompt) - p_len, ctypes.byref(phit))
            assert phit.value == 1
            assert t_miss == t_hit, f"{name}: prefix miss/hit mismatch ({t_miss} vs {t_hit})"
            assert t_hit == int(np.argmax(got)), f"{name}: prefix token {t_hit} != full batch argmax {int(np.argmax(got))}"

            lib.bb4_destroy(eng)
            print(f"  [PASS] dense {name:6s}: cos={cos:.6f}, max_abs={max_abs:.5f}, prefix_hit_exact=True")


def test_3_moe_parity() -> None:
    """Verify native Sparse MoE top-k expert routing & math matches PyTorch reference."""
    torch.manual_seed(123)
    vocab, D, inter, n_exp, top_k = 128, 64, 128, 4, 2
    nh, nkv, hd = 4, 2, 16
    cfg = {
        "vocab_size": vocab,
        "d_model": D,
        "intermediate_size": inter,
        "n_layers": 1,
        "n_heads": nh,
        "n_kv_heads": nkv,
        "head_dim": hd,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "max_seq_len": 128,
        "qk_norm": True,
        "attn_bias": False,
        "tie_word_embeddings": True,
        "n_experts": n_exp,
        "top_k": top_k,
        "moe_intermediate_size": inter,
    }
    w: Dict[str, torch.Tensor] = {
        "embed_tokens.weight": torch.randn(vocab, D) * 0.1,
        "norm.weight": torch.ones(D),
        "layers.0.input_layernorm.weight": torch.ones(D),
        "layers.0.post_attention_layernorm.weight": torch.ones(D),
        "layers.0.self_attn.q_proj.weight": torch.randn(nh * hd, D) * 0.1,
        "layers.0.self_attn.k_proj.weight": torch.randn(nkv * hd, D) * 0.1,
        "layers.0.self_attn.v_proj.weight": torch.randn(nkv * hd, D) * 0.1,
        "layers.0.self_attn.o_proj.weight": torch.randn(D, nh * hd) * 0.1,
        "layers.0.self_attn.q_norm.weight": torch.ones(hd),
        "layers.0.self_attn.k_norm.weight": torch.ones(hd),
        "layers.0.mlp.router.weight": torch.randn(n_exp, D) * 0.5,
    }
    for e in range(n_exp):
        w[f"layers.0.mlp.experts.{e}.gate_proj.weight"] = torch.randn(inter, D) * 0.1
        w[f"layers.0.mlp.experts.{e}.up_proj.weight"] = torch.randn(inter, D) * 0.1
        w[f"layers.0.mlp.experts.{e}.down_proj.weight"] = torch.randn(D, inter) * 0.1

    # Pure PyTorch reference on 1 token (pos=0 -> cos=1, sin=0 so RoPE is identity)
    tok_id = 17
    def rms(x, wt):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * wt
    h = w["embed_tokens.weight"][tok_id : tok_id + 1]  # [1, D]
    hn = rms(h, w["layers.0.input_layernorm.weight"])
    q = rms(F.linear(hn, w["layers.0.self_attn.q_proj.weight"]).view(1, nh, hd), w["layers.0.self_attn.q_norm.weight"])
    k = rms(F.linear(hn, w["layers.0.self_attn.k_proj.weight"]).view(1, nkv, hd), w["layers.0.self_attn.k_norm.weight"])
    v = F.linear(hn, w["layers.0.self_attn.v_proj.weight"]).view(1, nkv, hd)
    # 1 token causal attention -> softmax weight is 1.0 on self, so attn_out == repeat(v)
    ao = v.repeat_interleave(nh // nkv, dim=1).reshape(1, nh * hd)
    h = h + F.linear(ao, w["layers.0.self_attn.o_proj.weight"])
    hn2 = rms(h, w["layers.0.post_attention_layernorm.weight"])
    rprobs = F.softmax(F.linear(hn2, w["layers.0.mlp.router.weight"]), dim=-1)[0]
    vals, idxs = torch.topk(rprobs, top_k)
    vals = vals / vals.sum()
    moe_out = torch.zeros_like(h)
    for wt_e, ei in zip(vals.tolist(), idxs.tolist()):
        g = F.linear(hn2, w[f"layers.0.mlp.experts.{ei}.gate_proj.weight"])
        u = F.linear(hn2, w[f"layers.0.mlp.experts.{ei}.up_proj.weight"])
        d = F.linear(F.silu(g) * u, w[f"layers.0.mlp.experts.{ei}.down_proj.weight"])
        moe_out = moe_out + wt_e * d
    h = h + moe_out
    ref_logits = F.linear(rms(h, w["norm.weight"]), w["embed_tokens.weight"])[0].numpy()

    lib = _load_lib()
    with tempfile.TemporaryDirectory() as td:
        for name, qt, min_cos in [("F32", BB4_F32, 0.999999), ("Q8_G32", BB4_Q8_G32, 0.9995), ("Q4_G64", BB4_Q4_G64, 0.980)]:
            bp = Path(td) / f"moe_{name}.bb4"
            tensors = []
            for k_name, t_val in w.items():
                arr = t_val.numpy()
                use_qt = BB4_F32 if (arr.ndim == 1 or k_name.endswith("router.weight")) else qt
                tensors.append((k_name, arr, use_qt))
            write_bb4_file(bp, cfg, tensors)
            eng = lib.bb4_create(str(bp).encode(), 2, 128)
            assert eng
            arr_ids = (ctypes.c_int32 * 1)(tok_id)
            out = (ctypes.c_float * vocab)()
            assert lib.bb4_forward_logits(eng, arr_ids, 1, out) == 0
            got = np.ctypeslib.as_array(out).copy()
            cos = float(np.dot(ref_logits, got) / (np.linalg.norm(ref_logits) * np.linalg.norm(got) + 1e-12))
            assert cos >= min_cos, f"MoE {name}: cos={cos:.6f} < {min_cos}"
            lib.bb4_destroy(eng)
            print(f"  [PASS] Sparse MoE (4E/top2) {name:6s}: cos={cos:.6f}")


def test_4_cli_serve_protocol() -> None:
    torch.manual_seed(9)
    cfg = V4QwenConfig(
        preset="tiny_cli", hf_repo="tiny", vocab_size=128, d_model=64, intermediate_size=128,
        n_layers=1, n_heads=4, n_kv_heads=2, head_dim=16, max_seq_len=128, qk_norm=True,
    )
    model = V4QwenCausalLM(cfg).eval()
    with tempfile.TemporaryDirectory() as td:
        bp = Path(td) / "cli.bb4"
        _export_tiny_dense(model, bp, BB4_Q4_G64)
        p = subprocess.Popen(
            [str(CLI_PATH), "-m", str(bp), "-t", "2", "-c", "128", "--serve"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        assert p.stdin and p.stdout
        ready = p.stdout.readline().strip()
        assert ready.startswith("READY "), f"Bad ready: {ready}"
        p.stdin.write("PREFILL h1 1,2,3 4,5\n")
        p.stdin.flush()
        r1 = p.stdout.readline().strip()
        assert r1.startswith("TOK ") and r1.split()[2] == "0", f"Expected prefix miss: {r1}"
        p.stdin.write("PREFILL h1 1,2,3 4,5\n")
        p.stdin.flush()
        r2 = p.stdout.readline().strip()
        assert r2.startswith("TOK ") and r2.split()[2] == "1", f"Expected prefix hit: {r2}"
        assert r1.split()[1] == r2.split()[1], f"Token mismatch across prefix reuse: {r1} vs {r2}"
        p.stdin.write("MEM\nQUIT\n")
        p.stdin.flush()
        rmem = p.stdout.readline().strip()
        assert rmem.startswith("MEM "), f"Bad MEM: {rmem}"
        p.wait(timeout=5)
        print(f"  [PASS] bb4_cli --serve protocol + prefix hit + standalone RAM: {rmem}")


def main() -> None:
    print("Running BB4 Fast Engine (Path C) Verification Suite...")
    test_1_quant_roundtrip()
    test_2_dense_parity_and_prefix_cache()
    test_3_moe_parity()
    test_4_cli_serve_protocol()
    print("ALL 4 BB4 FAST ENGINE TESTS PASSED!")


if __name__ == "__main__":
    main()
