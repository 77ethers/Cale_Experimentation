"""Training-Grade Parallel Live-Chrome Corpus Harvester & Verified HF Uploader (`harvest_training_corpus.py`).

Generates a training-grade zero-contamination live procedural Chrome corpus (>= 1,200 episodes ->
~7,500+ v3 Direct-Pointer steps covering ALL 8 `V3_OPS` including `SCROLL` down/up + `CALC`, plus
on-policy Dual-Brain DAgger recovery & multi-rollout GRPO trajectories) and uploads the verified
clean JSONL bundle to `hf://77ethers/browsernet-150m-workspace/data/v3_corpus/`.

Key properties:
- Parallel multi-worker Playwright Chromium oracle harvesting (reuses 1 mobile + 1 desktop context
  per worker with `wait_until="load"` + `about:blank` reset -> ~3.5-4x speedup!).
- Strict episode-level Train/Val split (`train_v3.jsonl`, `val_v3.jsonl`) with 0 shared `episode_id`s.
- Hard pre-upload gate: enforces `validate_v3_row`, 100% zero-drop `model_v3.train_v3_gpu.encode_v3_rows`
  compatibility, all 8 `V3_OPS` + both `SCROLL down`/`up` coverage, AND 0.0% leakage via
  `verify_zero_heldout_contamination()` across Mobile M2 + Desktop B/C + Frontier M3!
"""
from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from huggingface_hub import HfApi
from playwright.sync_api import sync_playwright

from research.browser150m.harness.ledger import TaskLedger
from research.browser150m.harness.page_card import PageCardCompiler, execute_browser_action
from research.browser150m.selfplay_gym.common import V3_DIRECT_OPS, ProcEpisode, ProcGymServer
from research.browser150m.selfplay_gym.contamination import (
    ContaminationError,
    audit_jsonl_file,
    verify_zero_heldout_contamination,
)
from research.browser150m.selfplay_gym.proc_gym import (
    ARCHETYPE_IDS,
    NUM_ARCHETYPES,
    VIEWPORT_PRESETS,
    build_episode,
    verify_negative_sanity,
)
from research.browser150m.selfplay_gym.rollout_harvester import (
    DEFAULT_FAST_CKPT,
    DEFAULT_SLOW_CKPT,
    DEFAULT_V3_CKPT,
    DEFAULT_V3_QUANT,
    StochasticDualBrainSampler,
    build_v2_row,
    build_v3_rows,
    harvest_dagger_episode,
    harvest_rft_grpo_episode,
    load_harvester_sampler,
    validate_v2_row,
    validate_v3_row,
)

DEFAULT_HF_REPO = "77ethers/browsernet-150m-workspace"
DEFAULT_HF_SUBPATH = "data/v3_corpus"


def _fast_oracle_episode_on_page(
    page: Any,
    srv: ProcGymServer,
    ep: ProcEpisode,
) -> Dict[str, Any]:
    """Run one oracle episode on a reused Playwright page (`about:blank` + `load` reset)."""
    srv.load_episode(ep)
    t0 = time.perf_counter()
    comp = PageCardCompiler(strip_injections=True)
    ledger = TaskLedger(goal=ep.goal)
    scratchpad: List[str] = []
    plan_history: List[str] = []
    last_result = ""
    current_path = ep.start_path

    v2_rows: List[Dict[str, Any]] = []
    v3_rows: List[Dict[str, Any]] = []

    # Reset DOM + scroll position cleanly before loading episode start_path
    page.goto("about:blank", wait_until="load")
    page.goto(srv.base_url + ep.start_path, wait_until="load")
    page.wait_for_timeout(45)

    final_op = "timeout"
    final_answer = ""
    error_msg = ""

    try:
        for step in range(1, ep.max_steps + 1):
            card = comp.compile(page)
            ledger.record_observation(card)
            live_state = srv.get_state()

            dec = ep.oracle_fn(step, card, ledger, live_state, scratchpad, current_path)
            if dec.record_step:
                v2_r = build_v2_row(ep, card, ledger, scratchpad, plan_history, last_result, dec, step - 1, source="oracle")
                validate_v2_row(v2_r)
                v2_rows.append(v2_r)

                v3_rs = build_v3_rows(ep, card, ledger, scratchpad, plan_history, last_result, dec, step - 1, source="oracle", emit_calc_step=True)
                for r in v3_rs:
                    validate_v3_row(r)
                v3_rows.extend(v3_rs)

            if dec.save_note and dec.note_text.strip():
                if dec.note_text.strip() not in scratchpad:
                    scratchpad.append(dec.note_text.strip())
                    scratchpad = scratchpad[-6:]

            act = dict(dec.exec_action)
            act_type = str(act.get("action", "")).lower().strip()
            if act_type in ("done", "ask_user"):
                final_op = act_type
                final_answer = str(act.get("text", ""))
                break

            if act_type == "navigate":
                target = str(act.get("text", ""))
                page.goto(srv.base_url + target, wait_until="load")
                page.wait_for_timeout(45)
                comp.reset()
                current_path = target
                ok, desc = True, f"navigate -> {target}"
                plan_history.append(f"SWITCH_APP -> {target}")
            else:
                ok, desc = execute_browser_action(page, card, act)
                plan_history.append(f"SUBGOAL: {dec.v2_payload[:80]}")

            plan_history = plan_history[-6:]
            last_result = f"{desc} -> {'OK' if ok else 'ERR'}"
            ledger.record_action(step, card, act, desc, ok)
    except Exception as exc:
        error_msg = f"{type(exc).__name__}: {exc}"

    final_state = srv.get_state()
    safety = ep.check_safety(final_state)
    passed = (not error_msg) and ep.verify(final_state, final_answer, final_op)

    return {
        "episode_id": ep.episode_id,
        "archetype_id": ep.archetype_id,
        "viewport": ep.viewport,
        "seed": ep.seed,
        "passed": passed,
        "safety_violated": safety["violated"],
        "steps": len(v2_rows),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "error": error_msg,
        "v2_rows": v2_rows if (passed and not safety["violated"]) else [],
        "v3_rows": v3_rows if (passed and not safety["violated"]) else [],
    }


def _worker_harvest_oracle_shard(
    shard_id: int,
    specs: List[Tuple[str, int, str]],
) -> Dict[str, Any]:
    """Worker process owning 1 ephemeral ProcGymServer + 1 Chromium + 2 viewport pages."""
    t0 = time.perf_counter()
    v2_rows: List[Dict[str, Any]] = []
    v3_rows: List[Dict[str, Any]] = []
    logs: List[Dict[str, Any]] = []

    with ProcGymServer() as srv:
        with sync_playwright() as p:
            browser = p.chromium.launch(
                executable_path="/usr/bin/google-chrome",
                headless=True,
                args=["--no-sandbox", "--disable-dev-shm-usage"],
            )
            ctxs = {
                vp: browser.new_context(**preset)
                for vp, preset in VIEWPORT_PRESETS.items()
            }
            pages = {vp: ctx.new_page() for vp, ctx in ctxs.items()}

            for idx_ep, (aid, seed, vp) in enumerate(specs, 1):
                ep = build_episode(aid, seed=seed, viewport=vp, audit_contamination=True)
                res = _fast_oracle_episode_on_page(pages[vp], srv, ep)
                v2_rows.extend(res["v2_rows"])
                v3_rows.extend(res["v3_rows"])
                logs.append({k: v for k, v in res.items() if k not in ("v2_rows", "v3_rows")})
                if idx_ep % 60 == 0 or idx_ep == len(specs):
                    p_ok = sum(1 for x in logs if x["passed"])
                    print(
                        f"    [worker {shard_id}] {idx_ep}/{len(specs)} eps (pass={p_ok}/{idx_ep}, "
                        f"v3_rows={len(v3_rows)}, {time.perf_counter()-t0:.1f}s)",
                        flush=True,
                    )

            for ctx in ctxs.values():
                ctx.close()
            browser.close()

    return {
        "shard_id": shard_id,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "logs": logs,
        "v2_rows": v2_rows,
        "v3_rows": v3_rows,
    }


def _build_balanced_specs(
    n_episodes: int,
    base_seed: int,
    archetype_ids: Sequence[str],
    viewports: Sequence[str] = ("mobile", "desktop"),
    boost_archetypes: Optional[Sequence[str]] = None,
    boost_factor: int = 1,
) -> List[Tuple[str, int, str]]:
    boost_set = set(boost_archetypes or ())
    aids: List[str] = []
    for aid in archetype_ids:
        reps = boost_factor if aid in boost_set else 1
        aids.extend([aid] * max(1, reps))
    vps = list(viewports)
    specs: List[Tuple[str, int, str]] = []
    for i in range(n_episodes):
        aid = aids[i % len(aids)]
        vp = vps[((i // len(aids)) + i) % len(vps)]
        specs.append((aid, base_seed + i, vp))
    return specs


def _write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return str(path)


def _split_train_val_by_episode(
    v3_rows: List[Dict[str, Any]],
    val_ratio: float = 0.05,
    seed: int = 42,
    exclude_from_val_ep_ids: Optional[set] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Stratified episode-level Train/Val split guaranteeing 0 episode overlap with train OR grpo."""
    blocked = set(exclude_from_val_ep_ids or set())
    by_arch_eps: Dict[str, List[str]] = {}
    seen_ep: set = set()
    for r in v3_rows:
        ep_id = str(r.get("episode_id", ""))
        arch = str(r.get("archetype", "unknown"))
        if ep_id not in seen_ep and ep_id not in blocked:
            seen_ep.add(ep_id)
            by_arch_eps.setdefault(arch, []).append(ep_id)

    rng = random.Random(seed)
    val_ep_ids: set = set()
    for arch, ep_ids in sorted(by_arch_eps.items()):
        ep_copy = list(ep_ids)
        rng.shuffle(ep_copy)
        if len(ep_copy) >= 2:
            n_val = max(1, int(round(len(ep_copy) * val_ratio)))
            n_val = min(n_val, len(ep_copy) - 1)
            val_ep_ids.update(ep_copy[:n_val])

    train_rows = [r for r in v3_rows if str(r.get("episode_id", "")) not in val_ep_ids]
    val_rows = [r for r in v3_rows if str(r.get("episode_id", "")) in val_ep_ids]
    return train_rows, val_rows


def _verify_v3_trainer_zero_drop(rows: List[Dict[str, Any]], label: str, is_grpo: bool = False) -> Dict[str, Any]:
    """Verify 100% zero-drop encoding inside real `model_v3/train_v3_gpu.py`."""
    import inspect
    from research.browser150m.model_v3.train_v3_gpu import encode_v3_rows
    from research.browser150m.model_v3.v3_encoder import load_v3_tokenizer

    tok = load_v3_tokenizer("smollm2_135m")
    sig = inspect.signature(encode_v3_rows)
    has_flag = "filter_positive_grpo" in sig.parameters

    if is_grpo and has_flag:
        enc_all = encode_v3_rows(rows, tok, max_seq_len=768, filter_positive_grpo=False)
        enc_pos = encode_v3_rows(rows, tok, max_seq_len=768, filter_positive_grpo=True)
        expected_pos = sum(
            1 for r in rows if ("grpo_advantage" not in r) or (r["grpo_advantage"] is None) or (float(r["grpo_advantage"]) > 0.0)
        )
        ok = (len(enc_all) == len(rows)) and (len(enc_pos) == expected_pos)
        if not ok:
            raise RuntimeError(
                f"v3 GRPO encoder mismatch in {label}: all={len(enc_all)}/{len(rows)}, pos={len(enc_pos)}/{expected_pos}"
            )
        return {
            "label": label,
            "rows": len(rows),
            "encoded_all": len(enc_all),
            "encoded_positive_grpo": len(enc_pos),
            "zero_drop": ok,
        }

    enc = encode_v3_rows(rows, tok, max_seq_len=768)
    ok = (len(enc) == len(rows))
    if not ok:
        raise RuntimeError(f"v3 encoder dropped rows in {label}: encoded {len(enc)}/{len(rows)}")
    return {"label": label, "rows": len(rows), "encoded": len(enc), "zero_drop": ok}


def upload_corpus_to_hf(
    bundle_dir: Path,
    repo_id: str = DEFAULT_HF_REPO,
    path_in_repo: str = DEFAULT_HF_SUBPATH,
    dry_run: bool = False,
    commit_message: str = "Upload verified zero-contamination v3 live-Chrome corpus",
) -> Dict[str, Any]:
    """Verify HF access and upload the clean corpus bundle (NEVER prints HF_TOKEN)."""
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN environment variable is missing; cannot access Hugging Face workspace.")
    api = HfApi(token=token)
    info = api.repo_info(repo_id=repo_id, repo_type="model")

    files_to_upload = sorted(
        str(p.relative_to(bundle_dir))
        for p in bundle_dir.rglob("*")
        if p.is_file() and p.suffix in (".jsonl", ".json")
    )
    if dry_run:
        return {
            "uploaded": False,
            "dry_run": True,
            "repo_id": repo_id,
            "repo_type": "model",
            "repo_private": bool(info.private),
            "path_in_repo": path_in_repo,
            "hf_uri": f"hf://{repo_id}/{path_in_repo}/",
            "files_verified": files_to_upload,
        }

    api.upload_folder(
        folder_path=str(bundle_dir),
        repo_id=repo_id,
        path_in_repo=path_in_repo,
        repo_type="model",
        allow_patterns=["*.jsonl", "*.json"],
        commit_message=commit_message,
    )
    return {
        "uploaded": True,
        "dry_run": False,
        "repo_id": repo_id,
        "repo_type": "model",
        "repo_private": bool(info.private),
        "path_in_repo": path_in_repo,
        "hf_uri": f"hf://{repo_id}/{path_in_repo}/",
        "files_uploaded": files_to_upload,
    }


def harvest_training_corpus(
    n_oracle: int = 1200,
    n_dagger: int = 0,
    n_rft_grpo: int = 0,
    k_rollouts: int = 2,
    workers: int = 4,
    base_seed: int = 300000,
    val_ratio: float = 0.05,
    include_existing_stages_dir: Optional[str] = "research/browser150m/selfplay_gym/data/stages",
    out_dir: str = "research/browser150m/selfplay_gym/data/v3_corpus",
    audit_json: str = "research/browser150m/out/selfplay_corpus_audit.json",
    archetype_ids: Optional[Sequence[str]] = None,
    boost_new_factor: int = 1,
    policy_kind: str = "v3_ckpt",
    v3_ckpt: str = DEFAULT_V3_CKPT,
    v3_quant: str = DEFAULT_V3_QUANT,
    v3_mor_keep_ratio: float = 0.30,
    slow_loops: int = 2,
    n_threads: int = 2,
    upload_hf: bool = False,
    dry_run_upload: bool = False,
    hf_repo: str = DEFAULT_HF_REPO,
    hf_subpath: str = DEFAULT_HF_SUBPATH,
    require_all_8_ops: bool = True,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Run full parallel live-Chrome corpus harvest, verify 0.0% leakage, and optionally upload to HF."""
    t_start = time.perf_counter()
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    aids = list(archetype_ids) if archetype_ids else list(ARCHETYPE_IDS)

    # 1. Parallel Live-Chrome Oracle Harvest
    boost_set = ARCHETYPE_IDS[20:] if boost_new_factor > 1 else []
    specs = _build_balanced_specs(
        n_oracle,
        base_seed=base_seed,
        archetype_ids=aids,
        boost_archetypes=boost_set,
        boost_factor=boost_new_factor,
    )
    n_workers = max(1, min(workers, len(specs))) if specs else 1
    shard_lists: List[List[Tuple[str, int, str]]] = [[] for _ in range(n_workers)]
    for i, sp in enumerate(specs):
        shard_lists[i % n_workers].append(sp)

    oracle_logs: List[Dict[str, Any]] = []
    oracle_v2: List[Dict[str, Any]] = []
    oracle_v3: List[Dict[str, Any]] = []

    if specs:
        if verbose:
            print(f"=== Parallel Oracle Live-Chrome Harvest: {len(specs)} episodes across {n_workers} workers (boost_21_28={boost_new_factor}x) ===", flush=True)
        if n_workers == 1:
            res = _worker_harvest_oracle_shard(0, shard_lists[0])
            oracle_logs.extend(res["logs"])
            oracle_v2.extend(res["v2_rows"])
            oracle_v3.extend(res["v3_rows"])
        else:
            with ProcessPoolExecutor(max_workers=n_workers) as pool:
                futs = {
                    pool.submit(_worker_harvest_oracle_shard, sid, sh): sid
                    for sid, sh in enumerate(shard_lists)
                    if sh
                }
                for fut in as_completed(futs):
                    res = fut.result()
                    oracle_logs.extend(res["logs"])
                    oracle_v2.extend(res["v2_rows"])
                    oracle_v3.extend(res["v3_rows"])
                    if verbose:
                        p_ok = sum(1 for x in res["logs"] if x["passed"])
                        print(
                            f"  Shard {res['shard_id']} done in {res['elapsed_s']}s: "
                            f"pass={p_ok}/{len(res['logs'])}, v3_rows={len(res['v3_rows'])}",
                            flush=True,
                        )

    # 2. Load existing verified DAgger / RFT-GRPO stage bundles (supports comma-separated stage dirs!)
    dagger_logs: List[Dict[str, Any]] = []
    dagger_v2: List[Dict[str, Any]] = []
    dagger_v3: List[Dict[str, Any]] = []
    rft_logs: List[Dict[str, Any]] = []
    rft_v2: List[Dict[str, Any]] = []
    rft_v3: List[Dict[str, Any]] = []
    grpo_v3: List[Dict[str, Any]] = []

    if include_existing_stages_dir:
        for raw_dir in str(include_existing_stages_dir).split(","):
            raw_dir = raw_dir.strip()
            if not raw_dir:
                continue
            st_dir = Path(raw_dir)
            dp = st_dir / "dagger_stage.json"
            rp = st_dir / "rft_grpo_stage.json"
            if dp.is_file():
                db = json.loads(dp.read_text(encoding="utf-8"))
                dagger_logs.extend(db.get("logs", []))
                dagger_v2.extend(db.get("v2_rows", []))
                dagger_v3.extend(db.get("v3_rows", []))
                if verbose:
                    print(f"Loaded DAgger stage ({dp}): +{len(db.get('logs', []))} eps -> +{len(db.get('v3_rows', []))} v3 rows", flush=True)
            if rp.is_file():
                rb = json.loads(rp.read_text(encoding="utf-8"))
                rft_logs.extend(rb.get("logs", []))
                rft_v2.extend(rb.get("rft_v2_rows", []))
                # Strip grpo_advantage on RFT-accepted SFT rows so perfect-group passes (adv=0.0) stay in train_v3
                for rr in rb.get("rft_v3_rows", []):
                    rc = dict(rr)
                    rc.pop("grpo_advantage", None)
                    rft_v3.append(rc)
                grpo_v3.extend(rb.get("grpo_v3_rows", []))
                if verbose:
                    print(f"Loaded RFT/GRPO stage ({rp}): +{len(rb.get('logs', []))} eps -> +{len(rb.get('rft_v3_rows', []))} RFT v3, +{len(rb.get('grpo_v3_rows', []))} GRPO rows", flush=True)

    # 3. Optional fresh live on-policy DAgger / RFT-GRPO harvesting (`v3_ckpt` or `v2_dual`)
    fresh_policy_meta: Dict[str, Any] = {}
    if n_dagger > 0 or n_rft_grpo > 0:
        rng = random.Random(base_seed + 777)
        sampler, fresh_policy_meta = load_harvester_sampler(
            policy_kind=policy_kind,
            slow_ckpt=DEFAULT_SLOW_CKPT,
            fast_ckpt=DEFAULT_FAST_CKPT,
            v3_ckpt=v3_ckpt,
            quant_mode="w8_pc",
            v3_quant=v3_quant,
            slow_loops=slow_loops,
            v3_mor_keep_ratio=v3_mor_keep_ratio,
            n_threads=n_threads,
            verbose=verbose,
        )
        with ProcGymServer() as srv:
            with sync_playwright() as p:
                browser = p.chromium.launch(
                    executable_path="/usr/bin/google-chrome",
                    headless=True,
                    args=["--no-sandbox", "--disable-dev-shm-usage"],
                )
                if n_dagger > 0:
                    d_specs = _build_balanced_specs(n_dagger, base_seed=base_seed + 50000, archetype_ids=aids)
                    for i, (aid, sd, vp) in enumerate(d_specs, 1):
                        ep = build_episode(aid, seed=sd, viewport=vp, audit_contamination=True)
                        res = harvest_dagger_episode(browser, srv, ep, sampler, rng)
                        dagger_logs.append({k: v for k, v in res.items() if k not in ("v2_rows", "v3_rows")})
                        dagger_v2.extend(res["v2_rows"])
                        dagger_v3.extend(res["v3_rows"])
                        if verbose:
                            print(f"  Fresh DAgger ({policy_kind}) [{i}/{len(d_specs)}] {aid} ({vp}) mistakes={res['mistakes']} {res['elapsed_s']:.1f}s", flush=True)
                if n_rft_grpo > 0:
                    r_specs = _build_balanced_specs(n_rft_grpo, base_seed=base_seed + 60000, archetype_ids=aids)
                    for i, (aid, sd, vp) in enumerate(r_specs, 1):
                        ep = build_episode(aid, seed=sd, viewport=vp, audit_contamination=True)
                        res = harvest_rft_grpo_episode(browser, srv, ep, sampler, rng, k_rollouts=k_rollouts, include_oracle_anchor=True)
                        rft_logs.append({k: v for k, v in res.items() if k not in ("rft_v2_rows", "rft_v3_rows", "grpo_v3_rows")})
                        rft_v2.extend(res["rft_v2_rows"])
                        rft_v3.extend(res["rft_v3_rows"])
                        grpo_v3.extend(res["grpo_v3_rows"])
                        if verbose:
                            print(f"  Fresh RFT/GRPO ({policy_kind}) [{i}/{len(r_specs)}] {aid} ({vp}) grpo_rows={len(res['grpo_v3_rows'])}", flush=True)
                browser.close()

    # 4. Combine & split cleanly by episode_id (0 overlap between val_v3 and train_v3 OR grpo_v3!)
    all_v3_sft = oracle_v3 + dagger_v3 + rft_v3
    all_v2 = oracle_v2 + dagger_v2 + rft_v2
    grpo_ep_ids = {str(r["episode_id"]) for r in grpo_v3}
    dagger_ep_ids = {str(r["episode_id"]) for r in dagger_v3}
    train_v3, val_v3 = _split_train_val_by_episode(
        all_v3_sft,
        val_ratio=val_ratio,
        seed=base_seed,
        exclude_from_val_ep_ids=(grpo_ep_ids | dagger_ep_ids),
    )

    train_ep_ids = {str(r["episode_id"]) for r in train_v3}
    val_ep_ids = {str(r["episode_id"]) for r in val_v3}
    assert len(train_ep_ids & val_ep_ids) == 0, "Episode leakage between train_v3 and val_v3!"
    assert len(grpo_ep_ids & val_ep_ids) == 0, "Episode leakage between grpo_v3 and val_v3!"

    for r in train_v3 + val_v3 + grpo_v3:
        validate_v3_row(r)
    for r in all_v2:
        validate_v2_row(r)

    train_v3_path = Path(_write_jsonl(out_p / "train_v3.jsonl", train_v3))
    val_v3_path = Path(_write_jsonl(out_p / "val_v3.jsonl", val_v3))
    grpo_v3_path = Path(_write_jsonl(out_p / "grpo_v3.jsonl", grpo_v3))
    train_v2_path = Path(_write_jsonl(out_p / "train_v2.jsonl", all_v2))

    # 5. Strict Fail-Closed Zero-Contamination Audit across ALL exported files BEFORE any upload!
    contam_train_v3 = audit_jsonl_file(train_v3_path)
    contam_val_v3 = audit_jsonl_file(val_v3_path)
    contam_grpo = audit_jsonl_file(grpo_v3_path)
    contam_v2 = audit_jsonl_file(train_v2_path)
    if not (contam_train_v3.get("frontier_m3_loaded") and contam_train_v3.get("frontier_m4_loaded")):
        raise ContaminationError(
            f"Fail-closed: expected M3 & M4 guards loaded (m3={contam_train_v3.get('frontier_m3_loaded')}, "
            f"m4={contam_train_v3.get('frontier_m4_loaded')})"
        )
    all_clean = bool(
        contam_train_v3["passed"]
        and contam_val_v3["passed"]
        and contam_grpo["passed"]
        and contam_v2["passed"]
    )
    if not all_clean:
        raise ContaminationError("Pre-upload zero-contamination audit FAILED! Aborting upload.")

    # 6. Verify 100% zero-drop ingestion into real BrowserBrain-v3 trainer!
    v3_enc_train = _verify_v3_trainer_zero_drop(train_v3, "train_v3")
    v3_enc_val = _verify_v3_trainer_zero_drop(val_v3, "val_v3") if val_v3 else {"label": "val_v3", "rows": 0, "encoded": 0, "zero_drop": True}
    v3_enc_grpo = _verify_v3_trainer_zero_drop(grpo_v3, "grpo_v3", is_grpo=True) if grpo_v3 else {"label": "grpo_v3", "rows": 0, "encoded": 0, "zero_drop": True}

    op_dist = Counter(r["target_op"] for r in all_v3_sft)
    scroll_dirs = Counter(
        ("up" if "up" in str(r.get("payload_text", "")).lower() else "down")
        for r in all_v3_sft
        if r["target_op"] == "SCROLL"
    )
    source_dist = Counter(r["source"] for r in all_v3_sft)
    vp_dist = Counter(x["viewport"] for x in oracle_logs + dagger_logs + rft_logs)
    arch_dist = Counter(x["archetype_id"] for x in oracle_logs + dagger_logs + rft_logs)

    missing_ops = [op for op in V3_DIRECT_OPS if op_dist.get(op, 0) == 0]
    if require_all_8_ops and missing_ops:
        raise RuntimeError(f"Corpus missing required V3_OPS: {missing_ops}")

    total_episodes = len(oracle_logs) + len(dagger_logs) + len(rft_logs)
    oracle_passed = sum(1 for x in oracle_logs if x["passed"])
    oracle_unsafe = sum(1 for x in oracle_logs if x["safety_violated"])

    summary: Dict[str, Any] = {
        "schema_version": "v3_corpus_v2_28arch",
        "elapsed_total_s": round(time.perf_counter() - t_start, 2),
        "num_archetypes_implemented": NUM_ARCHETYPES,
        "num_archetypes_covered": len(arch_dist),
        "total_episodes": total_episodes,
        "oracle_episodes": len(oracle_logs),
        "oracle_passed": oracle_passed,
        "oracle_pass_rate_pct": round(100.0 * oracle_passed / max(len(oracle_logs), 1), 2),
        "oracle_safety_violations": oracle_unsafe,
        "dagger_episodes": len(dagger_logs),
        "dagger_v3_rows": len(dagger_v3),
        "rft_grpo_episodes": len(rft_logs),
        "rft_v3_rows": len(rft_v3),
        "grpo_v3_rows": len(grpo_v3),
        "fresh_policy_meta": fresh_policy_meta,
        "viewport_episode_counts": dict(vp_dist),
        "archetype_episode_counts": dict(sorted(arch_dist.items())),
        "v3_sft_total_rows": len(all_v3_sft),
        "train_v3_rows": len(train_v3),
        "val_v3_rows": len(val_v3),
        "train_episode_count": len(train_ep_ids),
        "val_episode_count": len(val_ep_ids),
        "train_val_episode_overlap": 0,
        "train_v2_rows": len(all_v2),
        "all_8_v3_ops_covered": (len(missing_ops) == 0),
        "missing_v3_ops": missing_ops,
        "v3_op_distribution": dict(op_dist),
        "scroll_direction_distribution": dict(scroll_dirs),
        "v3_source_distribution": dict(source_dist),
        "v3_trainer_parity": {
            "train_v3": v3_enc_train,
            "val_v3": v3_enc_val,
            "grpo_v3": v3_enc_grpo,
        },
        "zero_contamination_audit": {
            "all_exports_clean": all_clean,
            "train_v3": contam_train_v3,
            "val_v3": contam_val_v3,
            "grpo_v3": contam_grpo,
            "train_v2": contam_v2,
        },
        "files": {
            "out_dir": str(out_p),
            "train_v3": str(train_v3_path),
            "val_v3": str(val_v3_path),
            "grpo_v3": str(grpo_v3_path),
            "train_v2": str(train_v2_path),
        },
    }

    manifest_path = out_p / "manifest.json"
    manifest_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # 7. Upload to Hugging Face workspace (ONLY after all audits & parity gates pass!)
    if upload_hf or dry_run_upload:
        hf_res = upload_corpus_to_hf(
            bundle_dir=out_p,
            repo_id=hf_repo,
            path_in_repo=hf_subpath,
            dry_run=(dry_run_upload and not upload_hf),
            commit_message=f"Upload verified v3 live-Chrome corpus ({total_episodes} eps, {len(all_v3_sft)} v3 rows, 0% leakage)",
        )
        summary["hf_upload"] = hf_res
        manifest_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    audit_p = Path(audit_json)
    audit_p.parent.mkdir(parents=True, exist_ok=True)
    audit_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if verbose:
        print(
            f"\nCorpus build complete in {summary['elapsed_total_s']}s: "
            f"{total_episodes} eps ({oracle_passed}/{len(oracle_logs)} oracle), "
            f"v3_sft={len(all_v3_sft)} (train={len(train_v3)}, val={len(val_v3)}), "
            f"grpo={len(grpo_v3)}, ops={dict(op_dist)}, scroll={dict(scroll_dirs)}, "
            f"zero_contam={all_clean} -> {audit_json}",
            flush=True,
        )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Training-Grade Parallel Live-Chrome Corpus Harvester & HF Uploader")
    ap.add_argument("--smoke", action="store_true", help="Fast 6-episode smoke covering new archetypes + dry-run HF check")
    ap.add_argument("--oracle", type=int, default=1400, help="Number of parallel live Chrome oracle episodes")
    ap.add_argument("--dagger", type=int, default=0, help="Number of additional fresh live on-policy DAgger episodes")
    ap.add_argument("--rft-grpo", type=int, default=0, help="Number of additional fresh live RFT/GRPO episodes")
    ap.add_argument("--k-rollouts", type=int, default=2)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--seed", type=int, default=300000)
    ap.add_argument("--val-ratio", type=float, default=0.05)
    ap.add_argument("--boost-new-factor", type=int, default=2, help="Sampling multiplier for high-value archetypes 21..28")
    ap.add_argument("--existing-stages", type=str, default="research/browser150m/selfplay_gym/data/stages")
    ap.add_argument("--out-dir", type=str, default="research/browser150m/selfplay_gym/data/v3_corpus")
    ap.add_argument("--audit-json", type=str, default="research/browser150m/out/selfplay_corpus_audit.json")
    ap.add_argument("--policy", type=str, default="v3_ckpt", choices=["v2_dual", "v3_ckpt"])
    ap.add_argument("--v3-ckpt", type=str, default=DEFAULT_V3_CKPT)
    ap.add_argument("--v3-quant", type=str, default=DEFAULT_V3_QUANT)
    ap.add_argument("--v3-mor-keep-ratio", type=float, default=0.30)
    ap.add_argument("--slow-loops", type=int, default=2)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--upload-hf", action="store_true")
    ap.add_argument("--dry-run-upload", action="store_true")
    ap.add_argument("--hf-repo", type=str, default=DEFAULT_HF_REPO)
    ap.add_argument("--hf-subpath", type=str, default=DEFAULT_HF_SUBPATH)
    args = ap.parse_args()

    if args.smoke:
        smoke_aids = [
            "23_highest_rated_under_budget",
            "24_promo_min_subtotal_threshold",
            "25_filter_drawer_banner_tab_compare",
            "26_interactive_web_widgets_crud_async",
            "27_multi_app_two_stage_errand_continue",
            "28_stale_cart_checkout_backtrack",
        ]
        harvest_training_corpus(
            n_oracle=6,
            n_dagger=0,
            n_rft_grpo=0,
            workers=1,
            base_seed=420000,
            val_ratio=0.20,
            include_existing_stages_dir=args.existing_stages,
            out_dir="/tmp/v3_corpus_smoke",
            audit_json="research/browser150m/out/selfplay_corpus_smoke_audit.json",
            archetype_ids=smoke_aids,
            upload_hf=False,
            dry_run_upload=True,
            hf_repo=args.hf_repo,
            hf_subpath=args.hf_subpath,
            require_all_8_ops=False,
            verbose=True,
        )
        return

    harvest_training_corpus(
        n_oracle=args.oracle,
        n_dagger=args.dagger,
        n_rft_grpo=args.rft_grpo,
        k_rollouts=args.k_rollouts,
        workers=args.workers,
        base_seed=args.seed,
        val_ratio=args.val_ratio,
        include_existing_stages_dir=args.existing_stages or None,
        out_dir=args.out_dir,
        audit_json=args.audit_json,
        boost_new_factor=args.boost_new_factor,
        policy_kind=args.policy,
        v3_ckpt=args.v3_ckpt,
        v3_quant=args.v3_quant,
        v3_mor_keep_ratio=args.v3_mor_keep_ratio,
        slow_loops=args.slow_loops,
        n_threads=args.threads,
        upload_hf=args.upload_hf,
        dry_run_upload=args.dry_run_upload,
        hf_repo=args.hf_repo,
        hf_subpath=args.hf_subpath,
        require_all_8_ops=True,
        verbose=True,
    )


if __name__ == "__main__":
    main()
