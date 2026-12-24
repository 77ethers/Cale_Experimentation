"""Unit tests for BrowserBrain-v3 HTML-physics validity masking, --init-ckpt, and QAT STE modes."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import torch

sys.path.insert(0, ".")
from research.browser150m.model_v3.browser_brain_v3 import (
    BrowserBrainV3,
    BrowserBrainV3Config,
    _same_app_url,
    apply_html_physics_masks,
)
from research.browser150m.model_v3.train_v3_gpu import enable_ste_w4a_qat
from research.browser150m.model_v3.v3_encoder import (
    V3_OP_TO_ID,
    encode_v3_step_dict,
    load_v3_tokenizer,
)


def _tiny_model(tok) -> BrowserBrainV3:
    cfg = BrowserBrainV3Config(
        preset="smoke_tiny_qwen3",
        hf_repo="none",
        vocab_size=tok.get_vocab_size(),
        d_model=128,
        intermediate_size=256,
        n_layers=4,
        n_heads=4,
        n_kv_heads=2,
        head_dim=64,
        attn_bias=False,
        qk_norm=True,
        core_start=1,
        core_end=3,
        max_loops=2,
        mor_keep_ratio=0.50,
        mor_min_tokens=8,
        n_latent_thoughts=1,
    )
    return BrowserBrainV3(cfg).eval()


def test_same_app_url() -> None:
    assert _same_app_url("/m/shopbox", "/m/shopbox")
    assert _same_app_url("http://127.0.0.1:8765/m/shopbox/cart?x=1", "/m/shopbox")
    assert not _same_app_url("http://127.0.0.1:8765/m/shopbox/cart", "/m/walletbox")
    assert not _same_app_url("http://127.0.0.1:8765/m/shopbox2", "/m/shopbox")
    assert _same_app_url("https://example.org/page", "https://example.org/page/")
    assert not _same_app_url("https://a.example.org/page", "https://b.example.org/page")
    print("  [PASS] test_same_app_url")


def test_html_physics_masks_direct_and_act_step() -> None:
    tok = load_v3_tokenizer("smollm2_135m")
    m = _tiny_model(tok)

    # Case 1: Single-app external screen with ONLY a button -> SWITCH_APP, SELECT, TYPE must all be masked!
    step_single = {
        "goal": "Click Submit.",
        "available_apps": ["https://external.example/task"],
        "scratchpad": [],
        "title": "Single Page",
        "url": "https://external.example/task",
        "elements": [
            {"id": 7, "kind": "BTN", "label": "Submit", "value": "", "options": [], "disabled": False, "selected": False, "pos": "mid-C"},
        ],
    }
    enc1 = encode_v3_step_dict(tok, step_single, n_latent_thoughts=1)
    assert enc1["ctrl_kinds"] == ["BTN"]

    raw_op = torch.zeros(8)
    raw_op[V3_OP_TO_ID["SWITCH_APP"]] = 100.0
    raw_op[V3_OP_TO_ID["SELECT"]] = 90.0
    raw_op[V3_OP_TO_ID["TYPE"]] = 80.0
    raw_op[V3_OP_TO_ID["CLICK"]] = 5.0
    raw_app = torch.tensor([50.0])

    op_m, _, sel_m, type_m = apply_html_physics_masks(raw_op, raw_app, enc1, current_url=step_single["url"])
    assert op_m[V3_OP_TO_ID["SWITCH_APP"]].item() <= -1e8
    assert op_m[V3_OP_TO_ID["SELECT"]].item() <= -1e8
    assert op_m[V3_OP_TO_ID["TYPE"]].item() <= -1e8
    assert int(op_m.argmax().item()) == V3_OP_TO_ID["CLICK"]
    assert sel_m == [False] and type_m == [False]

    # End-to-end act_step() check forcing SWITCH_APP=+100 -> must fall back to CLICK #7!
    orig_fwd = m.forward_v3

    def _force_switch(*args, **kwargs):
        out = orig_fwd(*args, **kwargs)
        out["op_logits"] = raw_op.unsqueeze(0).clone()
        return out

    with patch.object(m, "forward_v3", side_effect=_force_switch):
        act1 = m.act_step(step_single, tok=tok, n_loops=2)
    assert act1["action"] == "click" and act1["id"] == 7, f"Unexpected action: {act1}"

    # Case 2: Multi-app task -> SWITCH_APP must NEVER point to currently open app URL!
    step_multi = {
        "goal": "Switch to wallet app.",
        "available_apps": ["/m/shopbox", "/m/walletbox"],
        "scratchpad": [],
        "title": "ShopBox Cart",
        "url": "http://127.0.0.1:8000/m/shopbox/cart",
        "elements": [
            {"id": 0, "kind": "BTN", "label": "Pay", "value": "", "options": [], "disabled": False, "selected": False, "pos": "bot-C"},
        ],
    }
    raw_op2 = torch.full((8,), -10.0)
    raw_op2[V3_OP_TO_ID["SWITCH_APP"]] = 50.0
    raw_app2 = torch.tensor([100.0, -5.0])  # Raw logits strongly prefer current app 0!

    def _force_same_app(*args, **kwargs):
        out = orig_fwd(*args, **kwargs)
        out["op_logits"] = raw_op2.unsqueeze(0).clone()
        out["app_logits"] = raw_app2.unsqueeze(0).clone()
        return out

    with patch.object(m, "forward_v3", side_effect=_force_same_app):
        act2 = m.act_step(step_multi, tok=tok, n_loops=2)
    assert act2["action"] == "navigate" and act2["text"] == "/m/walletbox", f"Unexpected action: {act2}"

    # Case 3: Mixed BTN + SEL + TEXTAREA screen -> SELECT points ONLY to SEL, TYPE points ONLY to editable!
    step_mixed = {
        "goal": "Sort and type query.",
        "available_apps": ["/m/shopbox"],
        "scratchpad": [],
        "title": "Catalog",
        "url": "/m/shopbox",
        "elements": [
            {"id": 10, "kind": "BTN", "label": "Checkout", "value": "", "options": [], "disabled": False, "selected": False, "pos": "top-L"},
            {"id": 11, "kind": "SEL", "label": "Sort", "value": "A", "options": ["A", "B"], "disabled": False, "selected": False, "pos": "top-C"},
            {"id": 12, "kind": "TEXTAREA", "label": "Notes", "value": "", "options": [], "disabled": False, "selected": False, "pos": "mid-C"},
            {"id": 13, "kind": "SEL", "label": "EmptySel", "value": "", "options": [], "disabled": False, "selected": False, "pos": "bot-C"},
        ],
    }
    raw_ctrl_btn_bias = torch.tensor([100.0, -2.0, -3.0, 80.0])  # BTN #10 and empty SEL #13 have highest raw logits!

    raw_op_sel = torch.full((8,), -10.0)
    raw_op_sel[V3_OP_TO_ID["SELECT"]] = 50.0

    def _force_sel(*args, **kwargs):
        out = orig_fwd(*args, **kwargs)
        out["op_logits"] = raw_op_sel.unsqueeze(0).clone()
        out["ctrl_logits"] = raw_ctrl_btn_bias.unsqueeze(0).clone()
        return out

    with patch.object(m, "forward_v3", side_effect=_force_sel):
        act3 = m.act_step(step_mixed, tok=tok, n_loops=2)
    assert act3["action"] == "select" and act3["id"] == 11 and act3["text"] in ("A", "B"), f"Unexpected SELECT: {act3}"

    raw_op_type = torch.full((8,), -10.0)
    raw_op_type[V3_OP_TO_ID["TYPE"]] = 50.0

    def _force_type(*args, **kwargs):
        out = orig_fwd(*args, **kwargs)
        out["op_logits"] = raw_op_type.unsqueeze(0).clone()
        out["ctrl_logits"] = raw_ctrl_btn_bias.unsqueeze(0).clone()
        return out

    with patch.object(m, "forward_v3", side_effect=_force_type):
        act4 = m.act_step(step_mixed, tok=tok, n_loops=2, max_new_tokens=3)
    assert act4["action"] == "type" and act4["id"] == 12, f"Unexpected TYPE: {act4}"
    print("  [PASS] test_html_physics_masks_direct_and_act_step")


def test_qat_symmetric_and_init_ckpt_roundtrip() -> None:
    tok = load_v3_tokenizer("smollm2_135m")
    for sym in (False, True):
        m = _tiny_model(tok).train()
        n_q = enable_ste_w4a_qat(m, group_size=64, skip_attn=False, symmetric=sym)
        assert n_q == 28, f"Expected 28 layers, got {n_q}"
        x = torch.randint(0, 100, (1, 16))
        out = m.forward_v3(
            x,
            dec_pos=torch.tensor([15]),
            ctrl_positions=torch.tensor([[8]]),
            ctrl_valid_mask=torch.tensor([[True]]),
            app_positions=torch.tensor([[4]]),
            app_valid_mask=torch.tensor([[True]]),
            latent_positions=torch.tensor([[15]]),
            n_loops=2,
            return_all_loops=True,
        )
        loss = out["op_logits"].pow(2).mean() + out["ctrl_logits"].pow(2).mean()
        loss.backward()
        assert m.layers[1].mlp.down_proj.weight.grad is not None
        assert torch.isfinite(m.layers[1].mlp.down_proj.weight.grad).all()

    # Save BF16 checkpoint -> reload with strict=True in FP32 (matching --init-ckpt!)
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "init_test.pt"
        m0 = _tiny_model(tok).eval()
        sd_bf16 = {k: (v.to(torch.bfloat16) if v.is_floating_point() else v) for k, v in m0.state_dict().items()}
        torch.save({"arch": "BrowserBrainV3", "config": m0.export_config_dict(), "model_state_dict": sd_bf16}, p)
        ck = torch.load(p, map_location="cpu", weights_only=False)
        m1 = BrowserBrainV3(BrowserBrainV3Config(**ck["config"])).train()
        m1.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in ck["model_state_dict"].items()}, strict=True)
        assert next(m1.parameters()).dtype == torch.float32
    print("  [PASS] test_qat_symmetric_and_init_ckpt_roundtrip")


def main() -> None:
    print("=== BrowserBrain-v3 Unit Test Suite ===")
    test_same_app_url()
    test_html_physics_masks_direct_and_act_step()
    test_qat_symmetric_and_init_ckpt_roundtrip()
    print("ALL 3/3 MODEL_V3 UNIT TESTS PASSED!")


if __name__ == "__main__":
    main()
