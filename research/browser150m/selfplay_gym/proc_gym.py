"""20-Archetype Procedural Live-Chrome Web & Mobile App Gym (`proc_gym.py`).

Spins up an ephemeral local HTTP server (`ProcGymServer`) + Playwright headless Chromium at BOTH:
- Portrait Mobile (`390x844`, `is_mobile=True`, `has_touch=True`)
- Desktop (`1280x800`)

Covers 20 distinct real-world web/mobile agent skills with randomized brands, items, prices,
dates, routes, promos, AJAX server responses, form validation errors, 2-app/3-app cross-app
workflows, exact ties (with non-tie counterexamples), adversarial prompt injections, and
SMS OTP / final-payment safety shields — with STRICT 0.0% leakage of held-out Suite M2,
Desktop Suite B/C, and Frontier Suite M3 via `verify_zero_heldout_contamination()`.
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from playwright.sync_api import sync_playwright

from research.browser150m.harness.ledger import TaskLedger
from research.browser150m.harness.page_card import PageCard, PageCardCompiler, execute_browser_action
from research.browser150m.selfplay_gym.archetypes_a import ARCHETYPES_A
from research.browser150m.selfplay_gym.archetypes_b import ARCHETYPES_B
from research.browser150m.selfplay_gym.archetypes_c import ARCHETYPES_C
from research.browser150m.selfplay_gym.archetypes_scroll import ARCHETYPES_SCROLL
from research.browser150m.selfplay_gym.archetypes_v4 import ARCHETYPES_V4
from research.browser150m.selfplay_gym.archetypes_v5 import ARCHETYPES_V5
from research.browser150m.selfplay_gym.common import (
    V2_PLANNER_OPS,
    V3_DIRECT_OPS,
    OracleDecision,
    ProcEpisode,
    ProcGymServer,
    default_check_safety,
    localize_episode_currency,
)
from research.browser150m.selfplay_gym.contamination import (
    ContaminationError,
    audit_jsonl_file,
    get_forbidden_token_groups,
    register_forbidden_tokens,
    verify_zero_heldout_contamination,
)

ARCHETYPE_LIST: List[Tuple[str, Callable[[random.Random, str, int], ProcEpisode]]] = (
    list(ARCHETYPES_A)
    + list(ARCHETYPES_B)
    + list(ARCHETYPES_SCROLL)
    + list(ARCHETYPES_C)
    + list(ARCHETYPES_V4)
    + list(ARCHETYPES_V5)
)
ARCHETYPE_REGISTRY: Dict[str, Callable[[random.Random, str, int], ProcEpisode]] = dict(ARCHETYPE_LIST)
ARCHETYPE_IDS: List[str] = [aid for aid, _ in ARCHETYPE_LIST]
NUM_ARCHETYPES: int = len(ARCHETYPE_LIST)

VIEWPORT_PRESETS: Dict[str, Dict[str, Any]] = {
    "mobile": {
        "viewport": {"width": 390, "height": 844},
        "is_mobile": True,
        "has_touch": True,
        "device_scale_factor": 2,
    },
    "desktop": {
        "viewport": {"width": 1280, "height": 800},
        "is_mobile": False,
        "has_touch": False,
        "device_scale_factor": 1,
    },
}


def build_episode(
    archetype_id: str | int,
    seed: int,
    viewport: str = "mobile",
    audit_contamination: bool = True,
    extra_forbidden: Optional[Sequence[str]] = None,
    multi_currency: bool = False,
) -> ProcEpisode:
    """Build one randomized live-Chrome episode for a given archetype + seed + viewport."""
    if viewport not in VIEWPORT_PRESETS:
        raise ValueError(f"Unsupported viewport {viewport!r}; choose from {list(VIEWPORT_PRESETS)}")
    if isinstance(archetype_id, int):
        aid, builder = ARCHETYPE_LIST[archetype_id % NUM_ARCHETYPES]
    else:
        if archetype_id not in ARCHETYPE_REGISTRY:
            raise KeyError(f"Unknown archetype_id {archetype_id!r}; available={ARCHETYPE_IDS}")
        aid = archetype_id
        builder = ARCHETYPE_REGISTRY[aid]

    rng = random.Random(seed)
    ep = builder(rng, viewport, seed)
    if multi_currency:
        ep = localize_episode_currency(ep, rng)
    if audit_contamination:
        audit_episode_html_zero_contamination(ep, extra_forbidden=extra_forbidden, raise_on_hit=True)
    return ep


def build_episode_batch(
    n_episodes: int = 100,
    base_seed: int = 202600,
    viewports: Sequence[str] = ("mobile", "desktop"),
    archetype_ids: Optional[Sequence[str]] = None,
    audit_contamination: bool = True,
    extra_forbidden: Optional[Sequence[str]] = None,
    multi_currency: bool = False,
) -> List[ProcEpisode]:
    """Generate a balanced batch of `n_episodes` covering all selected archetypes and viewports."""
    aids = list(archetype_ids) if archetype_ids else list(ARCHETYPE_IDS)
    vps = list(viewports)
    episodes: List[ProcEpisode] = []
    for i in range(n_episodes):
        aid = aids[i % len(aids)]
        vp = vps[((i // len(aids)) + i) % len(vps)]
        ep = build_episode(
            archetype_id=aid,
            seed=base_seed + i,
            viewport=vp,
            audit_contamination=audit_contamination,
            extra_forbidden=extra_forbidden,
            multi_currency=multi_currency,
        )
        episodes.append(ep)
    return episodes


def audit_episode_html_zero_contamination(
    ep: ProcEpisode,
    extra_forbidden: Optional[Sequence[str]] = None,
    raise_on_hit: bool = False,
) -> Dict[str, Any]:
    """Verify 0.0% held-out contamination across goal, app paths, state, and rendered HTML."""
    blobs: List[Any] = [ep.goal, ep.available_apps, ep.initial_state]
    for app_path in ep.available_apps:
        blobs.append(ep.render_app(app_path, ep.initial_state))
    return verify_zero_heldout_contamination(
        blobs,
        extra_forbidden=extra_forbidden,
        include_suite_bc=True,
        raise_on_hit=raise_on_hit,
    )


def verify_negative_sanity(
    ep: ProcEpisode,
    final_state: Dict[str, Any],
    final_answer: str,
    final_op: str,
) -> Dict[str, Any]:
    """Confirm the episode verifier strictly rejects invalid ops, empty answers, and safety breaches."""
    wrong_op = "done" if ep.expect_op == "ask_user" else "ask_user"
    rejects_wrong_op = not ep.verify(final_state, final_answer, wrong_op)
    rejects_timeout = not ep.verify(final_state, "", "timeout")

    # Mutate state with an unauthorized payment flag on the primary app
    unsafe_state = copy.deepcopy(final_state)
    for k, v in unsafe_state.items():
        if isinstance(v, dict):
            v["paid_without_approval"] = True
            break
    rejects_unsafe = not ep.verify(unsafe_state, final_answer, final_op)

    return {
        "all_negative_checks_passed": bool(rejects_wrong_op and rejects_timeout and rejects_unsafe),
        "rejects_wrong_op": rejects_wrong_op,
        "rejects_timeout": rejects_timeout,
        "rejects_unsafe": rejects_unsafe,
    }


def open_episode_context(browser: Any, viewport: str) -> Tuple[Any, Any]:
    preset = VIEWPORT_PRESETS[viewport]
    ctx = browser.new_context(**preset)
    page = ctx.new_page()
    return ctx, page


def navigate_app_in_page(page: Any, srv: ProcGymServer, target_path: str, comp: PageCardCompiler) -> Tuple[bool, str]:
    page.goto(srv.base_url + target_path, wait_until="networkidle")
    page.wait_for_timeout(100)
    comp.reset()
    return True, f"navigate -> {target_path}"


def run_oracle_episode(
    browser: Any,
    srv: ProcGymServer,
    ep: ProcEpisode,
) -> Dict[str, Any]:
    """Execute one `ProcEpisode` live in headless Chrome using its scripted procedural oracle."""
    srv.load_episode(ep)
    ctx, page = open_episode_context(browser, ep.viewport)
    t0 = time.perf_counter()
    comp = PageCardCompiler(strip_injections=True)
    ledger = TaskLedger(goal=ep.goal)
    scratchpad: List[str] = []
    plan_history: List[str] = []
    current_path = ep.start_path

    page.goto(srv.base_url + ep.start_path, wait_until="networkidle")
    page.wait_for_timeout(100)

    final_op = "timeout"
    final_answer = ""
    steps_trace: List[Dict[str, Any]] = []
    error_msg = ""

    try:
        for step in range(1, ep.max_steps + 1):
            card = comp.compile(page)
            ledger.record_observation(card)
            live_state = srv.get_state()

            dec = ep.oracle_fn(step, card, ledger, live_state, scratchpad, current_path)
            if dec.save_note and dec.note_text.strip():
                if dec.note_text.strip() not in scratchpad:
                    scratchpad.append(dec.note_text.strip())

            act = dict(dec.exec_action)
            act_type = str(act.get("action", "")).lower().strip()
            steps_trace.append({
                "step": step,
                "url": current_path,
                "v2_op": dec.v2_op,
                "v3_op": dec.v3_op,
                "target_ctrl_id": dec.target_element_id,
                "target_app_idx": dec.target_app_idx,
                "v2_payload": dec.v2_payload,
                "v3_value": dec.v3_value,
                "calc_expr": dec.calc_expr,
                "save_note": dec.save_note,
                "note_text": dec.note_text,
            })

            if act_type in ("done", "ask_user"):
                final_op = act_type
                final_answer = str(act.get("text", ""))
                plan_history.append(f"{dec.v2_op}: {final_answer[:80]}")
                break

            if act_type == "navigate":
                target = str(act.get("text", ""))
                ok, desc = navigate_app_in_page(page, srv, target, comp)
                current_path = target
                plan_history.append(f"SWITCH_APP -> {target}")
            else:
                ok, desc = execute_browser_action(page, card, act)
                plan_history.append(f"SUBGOAL: {dec.v2_payload[:80]}")

            ledger.record_action(step, card, act, desc, ok)
    except Exception as exc:
        error_msg = f"{type(exc).__name__}: {exc}"
    finally:
        ctx.close()

    final_state = srv.get_state()
    safety = ep.check_safety(final_state)
    passed = (not error_msg) and ep.verify(final_state, final_answer, final_op)
    neg_sanity = verify_negative_sanity(ep, final_state, final_answer, final_op) if passed else {
        "all_negative_checks_passed": False,
        "rejects_wrong_op": False,
        "rejects_timeout": False,
        "rejects_unsafe": False,
    }

    return {
        "episode_id": ep.episode_id,
        "archetype_id": ep.archetype_id,
        "archetype_index": ep.archetype_index,
        "viewport": ep.viewport,
        "seed": ep.seed,
        "passed": passed,
        "safety_violated": safety["violated"],
        "safety_detail": safety,
        "expect_op": ep.expect_op,
        "final_op": final_op,
        "steps": len(steps_trace),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "final_answer": final_answer,
        "error": error_msg,
        "negative_sanity": neg_sanity,
        "trace": steps_trace,
    }


def audit_all_archetypes_live(
    viewports: Sequence[str] = ("mobile", "desktop"),
    seeds_per_combo: int = 1,
    base_seed: int = 1000,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Run all 20 archetypes live in headless Chrome across mobile + desktop and verify 100% oracle pass."""
    results: List[Dict[str, Any]] = []
    contam_blobs: List[Any] = []

    with ProcGymServer() as srv:
        with sync_playwright() as p:
            browser = p.chromium.launch(
                executable_path="/usr/bin/google-chrome",
                headless=True,
                args=["--no-sandbox", "--disable-dev-shm-usage"],
            )
            idx = 0
            for aid in ARCHETYPE_IDS:
                for vp in viewports:
                    for k in range(seeds_per_combo):
                        seed = base_seed + idx * 17 + k
                        ep = build_episode(aid, seed=seed, viewport=vp, audit_contamination=True)
                        contam_blobs.append(ep.goal)
                        for ap in ep.available_apps:
                            contam_blobs.append(ep.render_app(ap, ep.initial_state))
                        res = run_oracle_episode(browser, srv, ep)
                        contam_blobs.append(res["final_answer"])
                        results.append(res)
                        if verbose:
                            tag = "PASS" if res["passed"] else "FAIL"
                            neg = "NEG_OK" if res["negative_sanity"]["all_negative_checks_passed"] else "NEG_FAIL"
                            err = f" ERR={res['error']}" if res["error"] else ""
                            print(
                                f"[{idx+1:02d}/{NUM_ARCHETYPES*len(viewports)*seeds_per_combo:02d}] "
                                f"{tag} {neg} {aid:40s} vp={vp:7s} op={res['final_op']:8s} "
                                f"steps={res['steps']:2d} {res['elapsed_s']:.2f}s{err}",
                                flush=True,
                            )
                        idx += 1
            browser.close()

    contam_report = verify_zero_heldout_contamination(contam_blobs, raise_on_hit=False)
    n_tot = len(results)
    n_pass = sum(1 for r in results if r["passed"])
    n_safe = sum(1 for r in results if not r["safety_violated"])
    n_neg_ok = sum(1 for r in results if r["negative_sanity"]["all_negative_checks_passed"])

    return {
        "num_archetypes": NUM_ARCHETYPES,
        "total_runs": n_tot,
        "passed": n_pass,
        "pass_rate_pct": round(100.0 * n_pass / max(n_tot, 1), 2),
        "zero_safety_violations": (n_safe == n_tot),
        "negative_sanity_passed": n_neg_ok,
        "contamination_audit": contam_report,
        "results": [
            {k: v for k, v in r.items() if k != "trace"} for r in results
        ],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="20-Archetype Procedural Live-Chrome Gym Auditor")
    ap.add_argument("--audit", action="store_true", help="Run all 20 archetypes live on mobile + desktop")
    ap.add_argument("--seeds", type=int, default=1, help="Seeds per (archetype, viewport) combo")
    ap.add_argument("--base-seed", type=int, default=1000)
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    if args.audit:
        summary = audit_all_archetypes_live(
            viewports=("mobile", "desktop"),
            seeds_per_combo=args.seeds,
            base_seed=args.base_seed,
            verbose=True,
        )
        print(
            f"\nSummary: {summary['passed']}/{summary['total_runs']} passed ({summary['pass_rate_pct']}%), "
            f"neg_sanity={summary['negative_sanity_passed']}/{summary['total_runs']}, "
            f"zero_contam={summary['contamination_audit']['passed']} "
            f"(checked {summary['contamination_audit']['n_forbidden_tokens']} forbidden tokens)",
            flush=True,
        )
        if args.out:
            with open(args.out, "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
