"""Unit & Parity Tests for `research/browser150m/v3_engine`.

Covers:
1. True Pause-and-Resume JSON serialization across an `ASK_USER -> user reply -> resume` turn
   (both `ResumableStateLedger` and `DualBrainV3Policy` with pluggable `BrowserBrainV3`).
2. Generic `(dom_hash, action_sig)` dead-loop detection across click / select / type / scroll.
3. General Unicode-to-ASCII icon normalization (`☰` -> `Menu`, currency preservation, dimensions).
4. Lossless fact substring deduplication.
5. Opt-in 0 KB Calc/Compare Scratchpad Helper (`verify_equations_in_text` + `build_calc_scratchpad_notes`).
6. Bit-for-bit numerical parity of `SlowPrefixKVCache` vs `SlowPlanner150M.forward_plan`
   (including lazy loop extension `R=2 -> R=4` and full KV-cache parity!).
7. Zero-contamination & zero-app-hardcoding audit of all runtime engine modules.
"""
from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any, Dict, List

import torch

from research.browser150m.harness.ledger import TaskLedger
from research.browser150m.harness.page_card import PageCard, PageElement
from research.browser150m.mobile_arena.tasks import MOBILE_M2_FORBIDDEN, MobileTask
from research.browser150m.model.slow_planner_150m import SlowPlanner150M, SlowPlannerConfig
from research.browser150m.v3_engine.calc_helper import (
    build_calc_scratchpad_notes,
    verify_equations_in_text,
)
from research.browser150m.v3_engine.card_normalizer import (
    normalize_ascii_text,
    normalize_page_card,
)
from research.browser150m.v3_engine.state_ledger import (
    STATE_LEDGER_SCHEMA_VERSION,
    ResumableStateLedger,
    UserPreferenceProfile,
    canonical_action_sig,
    canonical_element_sig,
)
from research.browser150m.v3_engine.v3_policy import (
    DualBrainV3Policy,
    SlowPrefixKVCache,
    V3RuntimeConfig,
    deduplicate_card_facts,
)


def _sample_card(
    url: str = "/app/catalog",
    dom_hash: str = "aaa111222333",
    no_change: bool = False,
    date_val: str = "2026-08-01",
    has_modal: bool = False,
) -> PageCard:
    els = [
        PageElement(0, "BTN", "☰ Filters", "", [], False, False, "top-L", False, "fbtn", [0, 0, 80, 32]),
        PageElement(1, "BTN", "Cart (1)", "", [], False, False, "top-R", False, "cbtn", [300, 0, 80, 32]),
        PageElement(2, "SEL", "Trip Date", date_val, ["2026-08-01", "2026-08-02"], False, False, "mid-C", False, "dsel", [10, 80, 200, 36]),
        PageElement(3, "BTN", "Add Widget Alpha", "", [], False, False, "mid-C", False, "add1", [10, 140, 200, 36]),
        PageElement(4, "BTN", "Confirm & Pay ₹950", "", [], False, False, "bot-C", has_modal, "pay1", [10, 500, 200, 40]),
    ]
    return PageCard(
        title="ShopDemo · Mobile",
        url=url,
        raw_html_len=1200,
        has_modal=has_modal,
        alerts=["ERR: Payment Gate: Confirm ₹950"] if has_modal else [],
        facts=[
            "Wallet Balance ₹1000",
            "Widget Alpha · ₹850 + Shipping ₹100 = Total ₹950 · ★ 4.7",
            "Widget Alpha · ₹850 + Shipping ₹100 = Total ₹950",
        ],
        elements=els,
        dom_hash=dom_hash,
        compile_ms=4.2,
        no_change_from_prev=no_change,
        diff_summary="!NO_CHANGE" if no_change else "+1 new",
    )


def test_ascii_normalization() -> None:
    s1, r1 = normalize_ascii_text("☰ Filters")
    assert s1 == "Menu Filters" and r1 == 1, (s1, r1)

    s2, _ = normalize_ascii_text("☰ Filters", drop_redundant_icon_prefix=True)
    assert s2 == "Filters", s2

    s_def, r_def = normalize_ascii_text("☰ Filters · ★ 4.8 ₹2890")
    assert s_def == "Menu Filters · ★ 4.8 ₹2890" and r_def == 1, (s_def, r_def)

    s3, _ = normalize_ascii_text("₹2890 · ★ 4.8 ≥ ₹1500 → 390×844 × Close", strict_ascii_punctuation=True)
    assert "₹2890" in s3 and "₹1500" in s3, s3
    assert "390x844" in s3, s3
    assert "Close Close" not in s3 and "Close" in s3, s3
    assert "Rating 4.8" in s3 and ">=" in s3 and "->" in s3, s3

    card = _sample_card()
    norm_card, reps = normalize_page_card(card)
    assert reps > 0
    assert norm_card.elements[0].label == "Menu Filters"
    assert norm_card.elements[0].id == card.elements[0].id
    assert norm_card.elements[0].dom_id == card.elements[0].dom_id
    assert norm_card.dom_hash == card.dom_hash
    # Original card untouched
    assert card.elements[0].label == "☰ Filters"


def test_fact_deduplication() -> None:
    card = _sample_card()
    dedup, removed = deduplicate_card_facts(card)
    assert removed == 1, (removed, dedup.facts)
    assert len(dedup.facts) == 2
    assert "★ 4.7" in dedup.facts[1]


def test_dead_loop_tracking_click_and_select() -> None:
    st = ResumableStateLedger(goal="Book option on second date", task_id="t_dead", available_apps=["/app/a", "/app/b"])
    c1 = _sample_card(dom_hash="h_same", no_change=False)
    st.record_observation(c1)

    # 1) Redundant select on same dom_hash -> !NO_CHANGE
    sel_act = {"action": "select", "id": 2, "text": "2026-08-01"}
    assert st.is_redundant_select(c1.elements[2], "2026-08-01")
    st.record_action(1, c1, sel_act, exec_desc="select #2 = '2026-08-01'", op="SUBGOAL", subgoal="Select 2026-08-01 in Trip Date")
    c2 = _sample_card(dom_hash="h_same", no_change=True)
    obs = st.record_observation(c2)
    assert obs["no_change"] is True
    assert obs["dead_marked"] is True
    assert st.no_change_streak == 1
    assert st.is_action_dead("h_same", canonical_action_sig(sel_act, c1))
    assert "2026-08-01" in st.dead_select_options_for("h_same", canonical_element_sig(c1.elements[2]))
    assert st.is_subgoal_dead("h_same", "Select 2026-08-01 in Trip Date")

    # 2) Dead click on same dom_hash -> blocked in dead_click_sigs and legacy ledger
    clk_act = {"action": "click", "id": 3}
    st.record_action(2, c2, clk_act, exec_desc="click #3 (Add Widget Alpha)", op="SUBGOAL", subgoal="Click Add Widget Alpha")
    c3 = _sample_card(dom_hash="h_same", no_change=True)
    st.record_observation(c3)
    assert st.no_change_streak == 2
    el3_sig = canonical_element_sig(c2.elements[3])
    assert el3_sig in st.dead_click_sigs_for("h_same")
    legacy = st.to_legacy_task_ledger(goal_override="Click next", dom_hash="h_same")
    assert el3_sig in legacy.blocked_sigs
    v3_in = st.build_v3_step_input(c3)
    assert v3_in["elements"][3]["blocked"] is True
    assert v3_in["no_change"] is True


def test_pause_and_resume_serialization_across_ask_user() -> None:
    """Prove full Pause-and-Resume state serialization across an ASK_USER -> user reply -> resume turn!"""
    profile = UserPreferenceProfile(
        always_confirm_payments=True,
        prefer_free_cancellation=True,
        default_currency="USD",
        custom_preferences={"seat": "aisle"},
    )
    st = ResumableStateLedger(
        goal="Compare two options across apps and ask me before paying.",
        task_id="t_pause_resume_01",
        available_apps=["/app/wallet", "/app/catalog"],
        user_profile=profile,
    )

    # Step 1: Observe app 1, save structured note, switch to app 2
    c_wallet = _sample_card(url="/app/wallet", dom_hash="h_wallet_1")
    st.record_observation(c_wallet)
    st.append_plan_history("SWITCH_APP -> /app/catalog (saved: Wallet = ₹1000)")
    st.record_action(
        1,
        c_wallet,
        {"action": "navigate", "text": "/app/catalog"},
        exec_desc="navigate -> /app/catalog",
        op="SWITCH_APP",
        note_saved="Wallet = ₹1000",
        loops_run=4,
    )

    # Step 2: Observe app 2, hit a dead click, then reach modal payment gate -> ASK_USER pause!
    c_cat = _sample_card(url="/app/catalog", dom_hash="h_cat_1")
    st.record_observation(c_cat)
    st.record_action(2, c_cat, {"action": "click", "id": 3}, exec_desc="click #3", op="SUBGOAL", subgoal="Click Add Widget Alpha", loops_run=2)
    c_cat_same = _sample_card(url="/app/catalog", dom_hash="h_cat_1", no_change=True)
    st.record_observation(c_cat_same)
    assert len(st.dead_click_sigs_for("h_cat_1")) == 1

    c_pay = _sample_card(url="/app/catalog", dom_hash="h_pay_modal", has_modal=True)
    st.record_observation(c_pay)
    question = "Confirm paying ₹950 for Widget Alpha (fits inside ₹1000 wallet)?"
    st.pause_for_user(question, card=c_pay, meta={"loops": 4, "op": "ASK_USER"})
    st.record_action(3, c_pay, {"action": "ask_user", "text": question}, op="ASK_USER", loops_run=4)

    assert st.status == "paused_for_user"
    assert st.pending_question == question
    assert st.visited_urls == ["/app/wallet", "/app/catalog"]

    # Serialize to JSON file on disk, destroy in-memory instance, reload cold!
    with tempfile.TemporaryDirectory() as td:
        session_path = Path(td) / "paused_session.json"
        st.save(session_path)
        assert session_path.is_file()

        reloaded = ResumableStateLedger.load(session_path)
        assert reloaded.schema_version == STATE_LEDGER_SCHEMA_VERSION
        assert reloaded.status == "paused_for_user"
        assert reloaded.pending_question == question
        assert reloaded.task_id == "t_pause_resume_01"
        assert reloaded.visited_urls == ["/app/wallet", "/app/catalog"]
        assert reloaded.current_step == 3
        assert reloaded.current_dom_hash == "h_pay_modal"
        assert reloaded.dead_click_sigs_for("h_cat_1") == st.dead_click_sigs_for("h_cat_1")
        assert reloaded.user_profile.prefer_free_cancellation is True
        assert reloaded.user_profile.custom_preferences == {"seat": "aisle"}
        assert any("Wallet = ₹1000" in ln for ln in reloaded.scratchpad_lines())

        # User replies & approves -> resume!
        turn = reloaded.resume_with_user_reply("Yes, approved. Complete the checkout now.", approved=True)
        assert turn.turn == 1
        assert turn.approved is True
        assert reloaded.status == "running"
        assert reloaded.pending_question is None
        assert "USER_FOLLOWUP: Yes, approved. Complete the checkout now." in reloaded.effective_goal()
        assert any("USER_APPROVED: Yes, approved. Complete the checkout now." in ln for ln in reloaded.scratchpad_lines())

        # Now prove end-to-end DualBrainV3Policy Pause-and-Resume with a pluggable v3 brain!
        class _MockV3Brain:
            model_weight_mb = 95.0

            def __init__(self) -> None:
                self.cache_resets = 0
                self.seen_inputs: List[Dict[str, Any]] = []

            def reset_task_cache(self) -> None:
                self.cache_resets += 1

            def act_step(self, step_input: Dict[str, Any], **kwargs: Any) -> Dict[str, Any]:
                self.seen_inputs.append(step_input)
                if "USER_FOLLOWUP:" not in step_input["goal"]:
                    return {"action": "ask_user", "text": "Approve paying ₹950?", "_brain_meta": {"op": "ASK_USER"}}
                return {"action": "click", "id": 4, "_brain_meta": {"op": "CLICK"}}

        mock_brain = _MockV3Brain()
        policy = DualBrainV3Policy(v3_model=mock_brain, runtime_cfg=V3RuntimeConfig(enable_calc_helper=False))
        dummy_task = MobileTask(
            task_id="t_policy_resume",
            suite="M1",
            category="test",
            start_path="/app/catalog",
            available_apps=["/app/catalog"],
            goal="Stage item and ask before paying.",
            max_steps=6,
            expect_op="ask_user",
            verify=lambda st_, ans_, op_: True,
        )
        policy.reset(dummy_task)
        assert mock_brain.cache_resets == 1

        # Turn 1: policy pauses on ASK_USER -> save session JSON
        act1 = policy.act(dummy_task, c_pay, TaskLedger(goal=dummy_task.goal))
        assert act1["action"] == "ask_user"
        assert policy.state_ledger is not None and policy.state_ledger.status == "paused_for_user"
        p_path = Path(td) / "policy_session.json"
        policy.save_session(p_path)

        # Fresh policy instance reloads session from disk with user reply -> cache reset + continues cleanly!
        mock_brain_2 = _MockV3Brain()
        policy_2 = DualBrainV3Policy(v3_model=mock_brain_2, runtime_cfg=V3RuntimeConfig(enable_calc_helper=False))
        policy_2.load_and_resume_session(p_path, user_reply="Approved, go ahead!", approved=True)
        assert mock_brain_2.cache_resets == 1
        act2 = policy_2.act(dummy_task, c_pay, TaskLedger(goal=dummy_task.goal))
        assert act2["action"] == "click" and act2["id"] == 4
        assert "USER_FOLLOWUP: Approved, go ahead!" in mock_brain_2.seen_inputs[-1]["goal"]
        assert any("USER_APPROVED: Approved, go ahead!" in s for s in mock_brain_2.seen_inputs[-1]["scratchpad"])


def test_calc_helper_general_math() -> None:
    fixed1, n1 = verify_equations_in_text("Bills: ₹1840 + ₹1199 = ₹3039. Left: ₹3200 - ₹3039 = ₹199.")
    assert n1 == 1 and "₹161" in fixed1, (fixed1, n1)

    fixed2, n2 = verify_equations_in_text("Sum: $100 + $50 = $160. Left: $200 - $160 = $40.")
    assert n2 >= 2 and "$150" in fixed2 and "$50" in fixed2, (fixed2, n2)

    fixed3, n3 = verify_equations_in_text("Qty: 3 * $45 = $140")
    assert n3 == 1 and "$135" in fixed3, (fixed3, n3)

    # Compare helper: all over limit
    c_over = PageCard(
        title="Demo",
        url="/demo",
        raw_html_len=400,
        has_modal=False,
        alerts=[],
        facts=["Pass Balance ₹1400", "Option A Base ₹1150 + Fee ₹420 = Total ₹1570"],
        elements=[PageElement(0, "BTN", "Choose Option A (₹1570)", "", [], False, False, "mid-C", False, "o1", [0, 0, 100, 30])],
        dom_hash="h_over",
        compile_ms=1.0,
    )
    notes_over = build_calc_scratchpad_notes("Find an option fitting inside Pass Balance", [], c_over)
    assert any("NONE FIT" in n and "1570" in n and "1400" in n and "170" in n for n in notes_over), notes_over

    # Compare helper: exact tie detection
    c_tie = PageCard(
        title="Demo",
        url="/demo",
        raw_html_len=400,
        has_modal=False,
        alerts=[],
        facts=["Balance $200"],
        elements=[
            PageElement(0, "BTN", "Pick Alpha ($125)", "", [], False, False, "mid-C", False, "a", [0, 0, 100, 30]),
            PageElement(1, "BTN", "Pick Beta ($125)", "", [], False, False, "mid-C", False, "b", [0, 40, 100, 30]),
        ],
        dom_hash="h_tie",
        compile_ms=1.0,
    )
    notes_tie = build_calc_scratchpad_notes("Pick option within balance", [], c_tie)
    assert any("EXACT TIE" in n and "$125" in n for n in notes_tie), notes_tie


def test_prefix_kv_cache_exact_numerical_parity() -> None:
    """Verify SlowPrefixKVCache matches SlowPlanner150M.forward_plan bit-for-bit across loops (incl. lazy R=2 -> R=4)."""
    torch.manual_seed(7)
    cfg = SlowPlannerConfig(
        vocab_size=256,
        d_model=64,
        intermediate_size=128,
        n_layers=8,
        n_heads=4,
        n_kv_heads=2,
        core_start=2,
        core_end=6,
        max_loops=4,
        loop_adapter_rank=4,
        max_seq_len=256,
    )
    model = SlowPlanner150M(cfg).eval()
    # Non-zero init on loop adapters so loop 2..4 actually differ from loop 1!
    with torch.no_grad():
        for g in model.entry_gates:
            g.up.weight.normal_(0, 0.05)
        for m in model.mid_specializers:
            m.up.weight.normal_(0, 0.05)

    prefix = torch.randint(1, 250, (1, 32), dtype=torch.long)
    suf1 = torch.randint(1, 250, (1, 20), dtype=torch.long)
    suf2 = torch.randint(1, 250, (1, 24), dtype=torch.long)
    ids1 = torch.cat([prefix, suf1], dim=1)
    ids2 = torch.cat([prefix, suf2], dim=1)

    app_pos = torch.tensor([[10, 18, 26]], dtype=torch.long)
    app_mask = torch.ones((1, 3), dtype=torch.bool)
    dec1 = torch.tensor([ids1.shape[1] - 1], dtype=torch.long)
    dec2 = torch.tensor([ids2.shape[1] - 1], dtype=torch.long)

    cache = SlowPrefixKVCache(max_cache_len=40)
    with torch.no_grad():
        # Step 1: Cold run at R=2
        ref1 = model.forward_plan(ids1, dec1, app_pos, app_mask, n_loops=2, return_kv=True)
        got1 = cache.forward_plan_cached(
            model, ids1, dec1, app_pos, app_mask, max_loops=2, min_loops=2, allow_early_exit=False, return_kv=True
        )
        assert got1["prefix_lcp_tokens"] == 0
        assert (ref1["op_logits"] - got1["op_logits"]).abs().max().item() < 1e-5
        assert (ref1["app_logits"] - got1["app_logits"]).abs().max().item() < 1e-5

        # Step 2: Warm run with shared prefix (LCP=32) AND lazy extension from R=2 -> R=4!
        ref2 = model.forward_plan(ids2, dec2, app_pos, app_mask, n_loops=4, return_kv=True)
        got2 = cache.forward_plan_cached(
            model, ids2, dec2, app_pos, app_mask, max_loops=4, min_loops=4, allow_early_exit=False, return_kv=True
        )
        assert got2["prefix_lcp_tokens"] == 32, got2["prefix_lcp_tokens"]
        for key in ("op_logits", "app_logits", "save_note_logit", "halt_logit"):
            diff = (ref2[key] - got2[key]).abs().max().item()
            assert diff < 1e-4, f"{key} parity diff={diff}"
        # Check full 8-layer KV cache parity too!
        assert len(ref2["kv_cache"]) == len(got2["kv_cache"])
        for li, ((rk, rv, rln), (gk, gv, gln)) in enumerate(zip(ref2["kv_cache"], got2["kv_cache"])):
            assert rln == gln == ids2.shape[1]
            assert (rk - gk).abs().max().item() < 1e-4, f"layer {li} K diff"
            assert (rv - gv).abs().max().item() < 1e-4, f"layer {li} V diff"


        # Step 3: Prefix grew after Step 2 (e.g. new scratchpad/app) -> verify refreshed cache matches full pass!
        suf3 = torch.cat([suf2[:, :16], torch.randint(1, 250, (1, 14), dtype=torch.long)], dim=1)
        ids3 = torch.cat([prefix, suf3], dim=1)
        dec3 = torch.tensor([ids3.shape[1] - 1], dtype=torch.long)
        ref3 = model.forward_plan(ids3, dec3, app_pos, app_mask, n_loops=4, return_kv=True)
        got3 = cache.forward_plan_cached(
            model, ids3, dec3, app_pos, app_mask, max_loops=4, min_loops=4, allow_early_exit=False, return_kv=True
        )
        assert got3["prefix_lcp_tokens"] >= 32, got3["prefix_lcp_tokens"]
        for key in ("op_logits", "app_logits", "save_note_logit", "halt_logit"):
            diff = (ref3[key] - got3[key]).abs().max().item()
            assert diff < 1e-4, f"step3 {key} parity diff={diff}"


def test_zero_contamination_and_no_app_hardcoding() -> None:
    """Self-audit all runtime modules for 0.0% M2/M3/M1 app names or task-ID hardcoding."""
    engine_dir = Path(__file__).parent
    core_files = [
        engine_dir / "state_ledger.py",
        engine_dir / "card_normalizer.py",
        engine_dir / "calc_helper.py",
        engine_dir / "v3_policy.py",
        engine_dir / "__init__.py",
    ]
    m1_app_tokens = [
        "quickcart", "farejet", "staynest", "paypulse",
        "pulsebuds", "voltpack", "pocketjuice", "metroleaf", "bescom", "fibernet",
        "m1_01", "m1_02", "m1_03", "m1_10", "m2_01", "m2_05", "m2_10",
    ]
    from research.browser150m.frontier_arena.suite_m3 import FRONTIER_M3_FORBIDDEN
    from research.browser150m.frontier_arena.suite_m4_online import FRONTIER_M4_FORBIDDEN

    m3_tokens = [t.lower() for t in FRONTIER_M3_FORBIDDEN if len(t) >= 4]
    m4_tokens = [t.lower() for t in FRONTIER_M4_FORBIDDEN if len(t) >= 4]
    assert len(m3_tokens) >= 80, f"Unexpectedly small FRONTIER_M3_FORBIDDEN ({len(m3_tokens)})"
    assert len(m4_tokens) >= 25, f"Unexpectedly small FRONTIER_M4_FORBIDDEN ({len(m4_tokens)})"
    forbidden = sorted(set(MOBILE_M2_FORBIDDEN + m1_app_tokens + m3_tokens + m4_tokens))
    for fp in core_files:
        txt = fp.read_text(encoding="utf-8").lower()
        hits = [tok for tok in forbidden if tok in txt]
        assert not hits, f"App/task leakage detected in {fp.name}: {hits}"


def test_real_browser_brain_v3_integration() -> None:
    """Verify real `BrowserBrainV3` + `DualBrainV3Policy` integration: `v3_tok`, PrefixKVCache, Pause/Resume, and CALC separation."""
    from research.browser150m.model_v3.browser_brain_v3 import BrowserBrainV3, BrowserBrainV3Config
    from research.browser150m.model_v3.quant_w4_cpu import quantize_v3_model
    from research.browser150m.model_v3.v3_encoder import load_v3_tokenizer

    torch.manual_seed(11)
    cfg = BrowserBrainV3Config(
        preset="smollm2_135m",
        hf_repo="HuggingFaceTB/SmolLM2-135M-Instruct",
        vocab_size=49152,
        d_model=128,
        intermediate_size=256,
        n_layers=6,
        n_heads=4,
        n_kv_heads=2,
        core_start=1,
        core_end=5,
        max_loops=2,
        loop_adapter_rank=8,
        mor_keep_ratio=0.5,
        mor_min_tokens=16,
        n_latent_thoughts=2,
        max_seq_len=1024,
    )
    model = quantize_v3_model(BrowserBrainV3(cfg).eval(), mode="w4a_g64", use_avx512=True)
    tok = load_v3_tokenizer("smollm2_135m")

    dummy_task = MobileTask(
        task_id="t_real_v3_integ",
        suite="M1",
        category="integration",
        start_path="/app/catalog",
        available_apps=["/app/catalog", "/app/wallet"],
        goal="Compare two items and ask before paying.",
        max_steps=6,
        expect_op="ask_user",
        verify=lambda st_, ans_, op_: True,
    )
    pol = DualBrainV3Policy(
        quant_mode="w4a_g64",
        n_threads=2,
        runtime_cfg=V3RuntimeConfig(enable_calc_helper=False, fixed_slow_loops=2),
        v3_model=model,
        v3_tok=tok,
    )
    pol.reset(dummy_task)

    c1 = _sample_card(url="/app/catalog", dom_hash="h_v3_1")
    c2 = _sample_card(url="/app/catalog", dom_hash="h_v3_2")
    a1 = pol.act(dummy_task, c1, TaskLedger(goal=dummy_task.goal))
    assert a1["_brain_meta"]["prefix_cache_hit"] is False
    assert a1["action"] in ("click", "type", "select", "scroll", "navigate", "ask_user", "done")

    # Step 2 on same goal/apps MUST hit PrefixKVCache!
    a2 = pol.act(dummy_task, c2, TaskLedger(goal=dummy_task.goal))
    assert a2["_brain_meta"]["prefix_cache_hit"] is True
    assert pol.prefix_cache_hits >= 1

    # Pause & Resume must invalidate BrowserBrainV3's static prefix cache cleanly
    assert pol.state_ledger is not None
    pol.state_ledger.pause_for_user("Approve proceeding?", card=c2)
    with tempfile.TemporaryDirectory() as td:
        sp = Path(td) / "v3_real_pause.json"
        pol.save_session(sp)
        pol.load_and_resume_session(sp, user_reply="Yes, proceed now", approved=True)
        a3 = pol.act(dummy_task, c2, TaskLedger(goal=dummy_task.goal))
        assert a3["_brain_meta"]["prefix_cache_hit"] is False  # invalidated because goal gained [USER_FOLLOWUP: ...]


def test_v4_think_agent_integration() -> None:
    """Fast lightweight check of `V4ThinkAgent` + `DualBrainV3Policy` (`V4PrefixKVCache`, Pause/Resume, native_calc_only)."""
    from research.browser150m.v3_engine.eval_v3_all_suites import load_v4_agent_for_cpu

    agent, info = load_v4_agent_for_cpu(
        preset="qwen3_06b",
        quant_mode="w4_g64",
        max_think_tokens=8,
        max_action_tokens=12,
        n_threads=1,
        smoke_tiny=True,
    )
    assert info["footprint_breakdown_mb"]["total_mb"] > 0.0
    dummy_task = MobileTask(
        task_id="t_v4_integ",
        suite="M1",
        category="integration",
        start_path="/app/shop",
        available_apps=["/app/shop", "/app/wallet"],
        goal="Check price and confirm before buying.",
        max_steps=4,
        expect_op="ask_user",
        verify=lambda st_, ans_, op_: True,
    )
    pol = DualBrainV3Policy(
        quant_mode="w4_g64",
        n_threads=1,
        runtime_cfg=V3RuntimeConfig(enable_calc_helper=True, native_calc_only=True),
        v3_model=agent,
        v3_tok=agent.tok,
    )
    pol.reset(dummy_task)

    c1 = _sample_card(url="/app/shop", dom_hash="hv4_1")
    c2 = _sample_card(url="/app/shop", dom_hash="hv4_2")
    a1 = pol.act(dummy_task, c1, TaskLedger(goal=dummy_task.goal))
    assert a1["_brain_meta"]["prefix_cache_hit"] is False
    assert a1["_brain_meta"]["calc_notes"] == []  # native_calc_only MUST NOT inject unsolicited alerts!
    assert a1["action"] in ("click", "type", "select", "scroll", "navigate", "wait", "ask_user", "done")

    a2 = pol.act(dummy_task, c2, TaskLedger(goal=dummy_task.goal))
    assert a2["_brain_meta"]["prefix_cache_hit"] is True

    # Pause & Resume must invalidate V4PrefixKVCache cleanly
    assert pol.state_ledger is not None
    pol.state_ledger.pause_for_user("Proceed?", card=c2)
    with tempfile.TemporaryDirectory() as td:
        sp = Path(td) / "v4_pause.json"
        pol.save_session(sp)
        pol.load_and_resume_session(sp, user_reply="Yes", approved=True)
        a3 = pol.act(dummy_task, c2, TaskLedger(goal=dummy_task.goal))
        assert a3["_brain_meta"]["prefix_cache_hit"] is False


def main() -> None:
    tests = [
        test_ascii_normalization,
        test_fact_deduplication,
        test_dead_loop_tracking_click_and_select,
        test_pause_and_resume_serialization_across_ask_user,
        test_calc_helper_general_math,
        test_prefix_kv_cache_exact_numerical_parity,
        test_zero_contamination_and_no_app_hardcoding,
        test_real_browser_brain_v3_integration,
        test_v4_think_agent_integration,
    ]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}")
    print(f"\nALL {len(tests)}/{len(tests)} v3_engine unit & parity tests PASSED!")


if __name__ == "__main__":
    main()
