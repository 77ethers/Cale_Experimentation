"""Nut 8c: Export & Benchmark BrowserNet-150M on ONNX Runtime FP32 / INT8 / 4-Bit MatMulNBits (4 CPU Cores).

Measures real 4-core Intel Xeon AVX-512 latency and verifies numerical logit parity against PyTorch FP32
so we only adopt genuine verified speedups with zero accuracy degradation.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Dict

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer

from research.browser150m.model.browsernet_150m import BrowserNet150Config, BrowserNet150Surgical


class DecideWrapper(torch.nn.Module):
    """Export-friendly wrapper returning (action_logits, pointer_logits, progress, uncertainty, halt_probs)."""

    def __init__(self, model: BrowserNet150Surgical, n_loops: int = 1) -> None:
        super().__init__()
        self.model = model
        self.n_loops = n_loops

    def forward(
        self,
        input_ids: torch.Tensor,
        dec_pos: torch.Tensor,
        el_positions: torch.Tensor,
        el_valid_mask: torch.Tensor,
        ctx_positions: torch.Tensor,
        ctx_valid_mask: torch.Tensor,
    ):
        out = self.model.forward_decide(
            input_ids=input_ids,
            dec_pos=dec_pos,
            el_positions=el_positions,
            el_valid_mask=el_valid_mask,
            ctx_positions=ctx_positions,
            ctx_valid_mask=ctx_valid_mask,
            n_loops=self.n_loops,
            return_all_loops=False,
            return_kv=False,
        )
        return (
            out["action_logits"],
            out["pointer_logits"],
            out["progress"],
            out["uncertainty"],
            out["halt_probs"],
        )


def _bench_ort(onnx_path: str, feed: Dict[str, np.ndarray], n_threads: int = 4, n_runs: int = 7):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = n_threads
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])
    active_inputs = {i.name for i in sess.get_inputs()}
    used_feed = {k: v for k, v in feed.items() if k in active_inputs}
    ref_out = sess.run(None, used_feed)
    ts = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        _ = sess.run(None, used_feed)
        ts.append((time.perf_counter() - t0) * 1000.0)
    ts.sort()
    size_mb = os.path.getsize(onnx_path) / (1024 * 1024)
    # Include external data file if present
    ext = onnx_path + ".data"
    if os.path.exists(ext):
        size_mb += os.path.getsize(ext) / (1024 * 1024)
    return round(ts[len(ts) // 2], 1), round(size_mb, 1), ref_out


def export_and_bench(
    ckpt_path: str | None = None,
    out_dir: str = "research/browser150m/runs/onnx",
    n_loops: int = 1,
    seq_len: int = 260,
    n_elements: int = 18,
    save_json: str = "research/browser150m/out/nut8c_onnx_4bit_cpu_bench.json",
) -> Dict[str, object]:
    torch.set_num_threads(4)
    if ckpt_path and Path(ckpt_path).is_file():
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg = BrowserNet150Config(**ckpt.get("config", {}))
        model = BrowserNet150Surgical(cfg)
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
    else:
        cfg = BrowserNet150Config()
        model = BrowserNet150Surgical(cfg)
    model.eval()

    wrap = DecideWrapper(model, n_loops=n_loops).eval()
    torch.manual_seed(42)
    input_ids = torch.randint(10, 20000, (1, seq_len), dtype=torch.long)
    dec_pos = torch.tensor([seq_len - 1], dtype=torch.long)
    el_pos = torch.linspace(80, seq_len - 10, n_elements).long().unsqueeze(0)
    el_mask = torch.ones((1, n_elements), dtype=torch.bool)
    ctx_pos = torch.tensor([[20, 40, 60, 75]], dtype=torch.long)
    ctx_mask = torch.ones((1, 4), dtype=torch.bool)

    # 1. PyTorch FP32 reference
    with torch.no_grad():
        pt_ref = wrap(input_ids, dec_pos, el_pos, el_mask, ctx_pos, ctx_mask)
        ts_fp32 = []
        for _ in range(5):
            t0 = time.perf_counter()
            wrap(input_ids, dec_pos, el_pos, el_mask, ctx_pos, ctx_mask)
            ts_fp32.append((time.perf_counter() - t0) * 1000.0)
    pt_fp32_ms = round(sorted(ts_fp32)[len(ts_fp32) // 2], 1)

    # 2. PyTorch dynamic INT8
    pt_int8_model = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8).eval()
    pt_int8_wrap = DecideWrapper(pt_int8_model, n_loops=n_loops).eval()
    with torch.no_grad():
        pt_int8_out = pt_int8_wrap(input_ids, dec_pos, el_pos, el_mask, ctx_pos, ctx_mask)
        ts_pt8 = []
        for _ in range(5):
            t0 = time.perf_counter()
            pt_int8_wrap(input_ids, dec_pos, el_pos, el_mask, ctx_pos, ctx_mask)
            ts_pt8.append((time.perf_counter() - t0) * 1000.0)
    pt_int8_ms = round(sorted(ts_pt8)[len(ts_pt8) // 2], 1)

    # 3. Export ONNX FP32 (legacy TorchScript exporter for clean MatMul nodes)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    fp32_path = str(Path(out_dir) / f"browsernet150m_L{n_loops}_fp32.onnx")
    int8_path = str(Path(out_dir) / f"browsernet150m_L{n_loops}_int8.onnx")
    q4_path = str(Path(out_dir) / f"browsernet150m_L{n_loops}_q4.onnx")

    export_kwargs = dict(
        input_names=["input_ids", "dec_pos", "el_positions", "el_valid_mask", "ctx_positions", "ctx_valid_mask"],
        output_names=["action_logits", "pointer_logits", "progress", "uncertainty", "halt_probs"],
        dynamic_axes={
            "input_ids": {1: "T"},
            "el_positions": {1: "M"},
            "el_valid_mask": {1: "M"},
            "ctx_positions": {1: "C"},
            "ctx_valid_mask": {1: "C"},
        },
        opset_version=17,
    )
    try:
        torch.onnx.export(wrap, (input_ids, dec_pos, el_pos, el_mask, ctx_pos, ctx_mask), fp32_path, dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(wrap, (input_ids, dec_pos, el_pos, el_mask, ctx_pos, ctx_mask), fp32_path, **export_kwargs)

    feed = {
        "input_ids": input_ids.numpy(),
        "dec_pos": dec_pos.numpy(),
        "el_positions": el_pos.numpy(),
        "el_valid_mask": el_mask.numpy(),
        "ctx_positions": ctx_pos.numpy(),
        "ctx_valid_mask": ctx_mask.numpy(),
    }

    ort_fp32_ms, ort_fp32_mb, ort_fp32_out = _bench_ort(fp32_path, feed)

    # 4. ONNX Dynamic INT8
    quantize_dynamic(fp32_path, int8_path, weight_type=QuantType.QUInt8)
    ort_int8_ms, ort_int8_mb, ort_int8_out = _bench_ort(int8_path, feed)

    # 5. ONNX 4-bit MatMulNBits (AVX-512 block-wise 4-bit!)
    q4_res = {}
    try:
        m_proto = onnx.load(fp32_path)
        q4 = MatMulNBitsQuantizer(m_proto, block_size=32, is_symmetric=True, accuracy_level=4)
        q4.process()
        q4.model.save_model_to_file(q4_path, use_external_data_format=False)
        ort_q4_ms, ort_q4_mb, ort_q4_out = _bench_ort(q4_path, feed)
        q4_res = {
            "median_ms": ort_q4_ms,
            "size_mb": ort_q4_mb,
            "ptr_argmax_match": int(np.argmax(ort_q4_out[1]) == int(pt_ref[1].argmax())),
            "act_argmax_match": int(np.argmax(ort_q4_out[0]) == int(pt_ref[0].argmax())),
            "ptr_max_diff": round(float(np.max(np.abs(ort_q4_out[1] - pt_ref[1].numpy()))), 4),
        }
    except Exception as e:
        q4_res = {"error": str(e)}

    summary = {
        "n_loops": n_loops,
        "seq_len": seq_len,
        "n_elements": n_elements,
        "pytorch_fp32_ms": pt_fp32_ms,
        "pytorch_int8_ms": pt_int8_ms,
        "ort_fp32": {"median_ms": ort_fp32_ms, "size_mb": ort_fp32_mb},
        "ort_int8": {
            "median_ms": ort_int8_ms,
            "size_mb": ort_int8_mb,
            "ptr_argmax_match": int(np.argmax(ort_int8_out[1]) == int(pt_ref[1].argmax())),
            "act_argmax_match": int(np.argmax(ort_int8_out[0]) == int(pt_ref[0].argmax())),
            "ptr_max_diff": round(float(np.max(np.abs(ort_int8_out[1] - pt_ref[1].numpy()))), 4),
        },
        "ort_q4_matmul_nbits": q4_res,
    }
    if save_json:
        Path(save_json).parent.mkdir(parents=True, exist_ok=True)
        Path(save_json).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--loops", type=int, default=1)
    ap.add_argument("--save-json", default="research/browser150m/out/nut8c_onnx_4bit_cpu_bench.json")
    args = ap.parse_args()
    export_and_bench(args.ckpt or None, n_loops=args.loops, save_json=args.save_json)
