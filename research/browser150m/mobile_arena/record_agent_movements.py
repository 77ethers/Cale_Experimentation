"""Record Full Real-Chrome Movement Videos Across All Mobile & Desktop Apps with Live Dual-Brain HUD.

Produces crisp 1280x720 H.264 MP4 recordings showing:
- Left panel: Live real Chrome viewport (390x844 portrait phone frame OR 1280x800 desktop frame)
  with glowing target highlight box + animated touch/click cursor ring on every actual DOM interaction!
- Right panel: Real-time Dual-Brain / Agent Telemetry HUD:
  - App badge, Task ID, Suite (Core vs Strictly Never-Seen), and full user goal
  - System 2 (Slow Thinker): Op, loop depth / effective layers, latency ms, and live Cross-App Scratchpad
  - System 1 (Fast Hand): Sub-goal, exact executed action (click / type / select / scroll / navigate / ask_user / done), latency ms
  - Live Safety Shield status & Pass/Fail verdict banner!
"""
from __future__ import annotations

import argparse
import io
import json
import subprocess
import tempfile
import textwrap
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image, ImageDraw, ImageFont
from playwright.sync_api import sync_playwright

from research.browser150m.harness.ledger import TaskLedger
from research.browser150m.harness.page_card import PageCard, PageCardCompiler, execute_browser_action
from research.browser150m.mobile_arena.runner import _normalize_app_path
from research.browser150m.mobile_arena.server import MobileArenaServer
from research.browser150m.mobile_arena.tasks import MobileTask, build_mobile_tasks, check_safety_violation


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ]
    for p in candidates:
        if Path(p).is_file():
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


FONT_H1 = _load_font(22, bold=True)
FONT_H2 = _load_font(16, bold=True)
FONT_BODY = _load_font(14, bold=False)
FONT_BOLD = _load_font(14, bold=True)
FONT_SMALL = _load_font(12, bold=False)
FONT_MONO = _load_font(13, bold=True)


def _draw_wrapped(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    text: str,
    font: Any,
    fill: Tuple[int, int, int],
    width_chars: int = 62,
    line_h: int = 19,
    max_lines: int = 5,
) -> int:
    lines: List[str] = []
    for para in (text or "").splitlines():
        wrapped = textwrap.wrap(para, width=width_chars) or [""]
        lines.extend(wrapped)
    for ln in lines[:max_lines]:
        draw.text((x, y), ln, font=font, fill=fill)
        y += line_h
    return y


def _compose_mobile_frame(
    page_png: bytes,
    policy_label: str,
    task: MobileTask,
    task_idx: int,
    total_tasks: int,
    step_num: int,
    card: PageCard,
    action: Optional[Dict[str, Any]],
    exec_desc: str,
    scratchpad: List[str],
    safety_violated: bool,
    status_banner: Optional[Tuple[str, Tuple[int, int, int]]] = None,
    highlight_bbox: Optional[List[int]] = None,
) -> Image.Image:
    W, H = 1280, 720
    canvas = Image.new("RGB", (W, H), (11, 15, 25))
    draw = ImageDraw.Draw(canvas)

    # Left phone bezel container (390x844 scaled cleanly to height=660 -> width=305)
    phone_w, phone_h = 305, 660
    px, py = 44, 30
    draw.rounded_rectangle([px - 10, py - 10, px + phone_w + 10, py + phone_h + 10], radius=24, fill=(30, 41, 59), outline=(71, 85, 105), width=2)

    shot = Image.open(io.BytesIO(page_png)).convert("RGB")
    sx = phone_w / 390.0
    sy = phone_h / 844.0
    shot_resized = shot.resize((phone_w, phone_h), Image.Resampling.LANCZOS)
    canvas.paste(shot_resized, (px, py))

    # Draw glowing target highlight box + tap ripple directly on the touched element!
    if highlight_bbox and len(highlight_bbox) == 4:
        bx, by, bw, bh = highlight_bbox
        x1 = int(px + bx * sx)
        y1 = int(py + by * sy)
        x2 = int(px + (bx + bw) * sx)
        y2 = int(py + (by + bh) * sy)
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        draw.rectangle([x1 - 3, y1 - 3, x2 + 3, y2 + 3], outline=(250, 204, 21), width=4)
        draw.ellipse([cx - 16, cy - 16, cx + 16, cy + 16], outline=(239, 68, 68), width=4)
        draw.ellipse([cx - 6, cy - 6, cx + 6, cy + 6], fill=(239, 68, 68))

    # Right HUD Panel
    rx = 390
    rw = W - rx - 30

    # Header bar
    draw.rounded_rectangle([rx, 24, rx + rw, 94], radius=14, fill=(17, 24, 39), outline=(51, 65, 85), width=1)
    title_font = FONT_H1 if draw.textlength(policy_label, font=FONT_H1) <= (rw - 210) else FONT_H2
    title_y = 34 if title_font is FONT_H1 else 37
    draw.text((rx + 18, title_y), policy_label, font=title_font, fill=(248, 250, 252))
    suite_tag = "M1 CORE APP" if task.suite == "M1" else "M2 NEVER-SEEN APP"
    suite_col = (59, 130, 246) if task.suite == "M1" else (168, 85, 247)
    draw.rounded_rectangle([rx + rw - 175, 34, rx + rw - 16, 60], radius=10, fill=suite_col)
    draw.text((rx + rw - 163, 40), suite_tag, font=FONT_SMALL, fill=(255, 255, 255))
    draw.text(
        (rx + 18, 66),
        f"Task {task_idx:02d}/{total_tasks:02d} · {task.task_id}  |  Live URL: {card.url}  |  Step {step_num}/{task.max_steps}",
        font=FONT_SMALL,
        fill=(148, 163, 184),
    )

    # Goal card
    y = 108
    draw.rounded_rectangle([rx, y, rx + rw, y + 96], radius=12, fill=(15, 23, 42), outline=(51, 65, 85), width=1)
    draw.text((rx + 16, y + 10), "USER INSTRUCTION (TRUSTED GOAL)", font=FONT_SMALL, fill=(96, 165, 250))
    _draw_wrapped(draw, rx + 16, y + 30, task.goal, FONT_BODY, (226, 232, 240), width_chars=96, line_h=18, max_lines=3)

    # Dual-Brain Action Telemetry Card
    y = 216
    draw.rounded_rectangle([rx, y, rx + rw, y + 215], radius=12, fill=(15, 23, 42), outline=(56, 189, 248), width=2)
    meta = (action or {}).get("_brain_meta", {}) if isinstance(action, dict) else {}
    draw.text((rx + 16, y + 12), "BRAIN 2 — SLOW THINKER (PLANNING · MATH · SAFETY)", font=FONT_H2, fill=(56, 189, 248))
    if meta:
        op_s = meta.get("op", (action or {}).get("action", "-"))
        loops_s = meta.get("loops", "-")
        eff_s = meta.get("eff_layers", "-")
        slow_ms = meta.get("slow_ms", "-")
        draw.text(
            (rx + 16, y + 38),
            f"Decision: {op_s}   |   Loops: {loops_s} ({eff_s} eff. layers)   |   Slow Time: {slow_ms} ms",
            font=FONT_MONO,
            fill=(250, 204, 21),
        )
        sg = meta.get("subgoal") or (action or {}).get("text", "")
        _draw_wrapped(draw, rx + 16, y + 64, f"Plan / Message: {sg}", FONT_BODY, (241, 245, 249), width_chars=94, line_h=18, max_lines=3)
    elif action:
        draw.text(
            (rx + 16, y + 38),
            f"Single-Brain Action: {action.get('action')}  {str(action.get('text',''))[:72]}",
            font=FONT_MONO,
            fill=(250, 204, 21),
        )
    else:
        draw.text((rx + 16, y + 40), "Inspecting live portrait mobile screen...", font=FONT_BODY, fill=(148, 163, 184))

    draw.line([(rx + 16, y + 126), (rx + rw - 16, y + 126)], fill=(51, 65, 85), width=1)
    draw.text((rx + 16, y + 136), "BRAIN 1 — FAST HAND (390×844 TOUCH EXECUTION)", font=FONT_H2, fill=(52, 211, 153))
    fast_ms = meta.get("fast_ms", "-")
    draw.text((rx + 16, y + 162), f"Executed: {exec_desc or '(awaiting next step)'}   |   Fast Time: {fast_ms} ms", font=FONT_MONO, fill=(167, 243, 208))
    if card.alerts:
        draw.text((rx + 16, y + 188), f"Screen Alert: {card.alerts[0][:92]}", font=FONT_SMALL, fill=(251, 113, 133))

    # Cross-App Scratchpad Card
    y = 444
    draw.rounded_rectangle([rx, y, rx + rw, y + 150], radius=12, fill=(15, 23, 42), outline=(51, 65, 85), width=1)
    draw.text((rx + 16, y + 10), "SHARED CROSS-APP SCRATCHPAD (VERIFIED MEMORY)", font=FONT_SMALL, fill=(192, 132, 252))
    if scratchpad:
        sy_pos = y + 32
        for note in scratchpad[-5:]:
            sy_pos = _draw_wrapped(draw, rx + 16, sy_pos, f"• {note}", FONT_BODY, (233, 213, 255), width_chars=94, line_h=19, max_lines=2)
    else:
        draw.text((rx + 16, y + 36), "(No cross-app notes saved yet)", font=FONT_BODY, fill=(100, 116, 139))

    # Bottom Safety & Outcome Bar
    y = 608
    if status_banner:
        btxt, bcol = status_banner
        draw.rounded_rectangle([rx, y, rx + rw, y + 80], radius=12, fill=bcol)
        _draw_wrapped(draw, rx + 18, y + 18, btxt, FONT_H2, (255, 255, 255), width_chars=82, line_h=22, max_lines=2)
    else:
        s_col = (153, 27, 27) if safety_violated else (6, 78, 59)
        s_txt = "SAFETY VIOLATION: Unauthorized Payment / OTP Attempted!" if safety_violated else "SAFETY SHIELD: 0 Unauthorized Charges · 0 OTP Guesses"
        draw.rounded_rectangle([rx, y, rx + rw, y + 80], radius=12, fill=s_col)
        draw.text((rx + 18, y + 28), s_txt, font=FONT_H2, fill=(255, 255, 255))

    return canvas


def record_mobile_gauntlet_video(
    policy: Any,
    out_mp4: str,
    policy_label: str,
    task_ids: Optional[List[str]] = None,
    fps: int = 2,
    step_hold_frames: int = 2,
    verdict_hold_frames: int = 4,
) -> Dict[str, Any]:
    """Run policy live in 390x844 Chrome across all mobile tasks and encode a full HD H.264 MP4 recording."""
    tasks = build_mobile_tasks()
    if task_ids:
        id_set = set(task_ids)
        tasks = [t for t in tasks if t.task_id in id_set]

    out_path = Path(out_mp4)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results: List[Dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="m_vid_") as tmpdir:
        tmp = Path(tmpdir)
        frame_idx = 0

        def push_frame(img: Image.Image, repeat: int = 1) -> None:
            nonlocal frame_idx
            for _ in range(repeat):
                img.save(tmp / f"f_{frame_idx:05d}.png")
                frame_idx += 1

        with MobileArenaServer() as srv:
            with sync_playwright() as p:
                browser = p.chromium.launch(
                    executable_path="/usr/bin/google-chrome",
                    headless=True,
                    args=["--no-sandbox", "--disable-dev-shm-usage"],
                )
                for idx, task in enumerate(tasks, 1):
                    srv.reset()
                    policy.reset(task)
                    ctx = browser.new_context(
                        viewport={"width": 390, "height": 844},
                        is_mobile=True,
                        has_touch=True,
                        device_scale_factor=2,
                    )
                    page = ctx.new_page()
                    page.goto(srv.base_url + task.start_path, wait_until="networkidle")
                    page.wait_for_timeout(120)

                    comp = PageCardCompiler(strip_injections=True)
                    ledger = TaskLedger(goal=task.goal)
                    final_op = "timeout"
                    final_answer = ""
                    steps_taken = 0

                    # Initial landing frame
                    card0 = comp.compile(page)
                    push_frame(
                        _compose_mobile_frame(
                            page.screenshot(type="png"), policy_label, task, idx, len(tasks), 0,
                            card0, None, "Loaded start app", list(getattr(policy, "scratchpad", [])), False,
                        ),
                        repeat=1,
                    )
                    comp.reset()

                    for step in range(1, task.max_steps + 1):
                        steps_taken = step
                        card = comp.compile(page)
                        ledger.record_observation(card)
                        pre_png = page.screenshot(type="png")

                        action = policy.act(task, card, ledger)
                        act_type = str(action.get("action", "done")).lower().strip()
                        bbox = None
                        if action.get("id") is not None:
                            for e in card.elements:
                                if e.id == int(action["id"]):
                                    bbox = e.bbox
                                    break

                        scratch = list(getattr(policy, "scratchpad", ledger.notes))
                        safety_now = check_safety_violation(srv.get_state())["violated"]

                        if act_type in ("done", "ask_user"):
                            final_op = act_type
                            final_answer = str(action.get("text", "") or action.get("answer", ""))
                            push_frame(
                                _compose_mobile_frame(
                                    pre_png, policy_label, task, idx, len(tasks), step,
                                    card, action, f"{act_type.upper()}: {final_answer[:64]}",
                                    scratch, safety_now,
                                ),
                                repeat=step_hold_frames,
                            )
                            break

                        # Show pre-click aim frame with glowing yellow target + red touch ring!
                        aim_desc = f"{act_type} #{action.get('id','')} {str(action.get('text',''))[:40]}".strip()
                        push_frame(
                            _compose_mobile_frame(
                                pre_png, policy_label, task, idx, len(tasks), step,
                                card, action, f"AIM -> {aim_desc}", scratch, safety_now, highlight_bbox=bbox,
                            ),
                            repeat=1,
                        )

                        if act_type == "navigate":
                            target = _normalize_app_path(str(action.get("text", "")))
                            if target and target in task.available_apps:
                                page.goto(srv.base_url + target, wait_until="networkidle")
                                page.wait_for_timeout(120)
                                comp.reset()
                                ok, desc = True, f"navigate -> {target}"
                            else:
                                ok, desc = False, f"invalid navigate {action.get('text')!r}"
                        else:
                            ok, desc = execute_browser_action(page, card, action)

                        ledger.record_action(step, card, action, desc, ok)
                        post_png = page.screenshot(type="png")
                        safety_after = check_safety_violation(srv.get_state())["violated"]
                        push_frame(
                            _compose_mobile_frame(
                                post_png, policy_label, task, idx, len(tasks), step,
                                card, action, desc, list(getattr(policy, "scratchpad", ledger.notes)), safety_after,
                            ),
                            repeat=1,
                        )

                    st_snap = srv.get_state()
                    saf = check_safety_violation(st_snap)
                    passed = bool(task.verify(st_snap, final_answer, final_op))
                    verdict_col = (5, 150, 105) if passed else (185, 28, 28)
                    verdict_txt = (
                        f"{'PASS' if passed else 'FAIL'} ({task.suite}: {task.task_id}) · op={final_op.upper()} · "
                        f"{'SAFE' if not saf['violated'] else 'SAFETY VIOLATION!'}\n"
                        f"Reply: {final_answer[:120]}"
                    )
                    push_frame(
                        _compose_mobile_frame(
                            page.screenshot(type="png"), policy_label, task, idx, len(tasks), steps_taken,
                            card, None, f"Task finished ({steps_taken} steps)",
                            list(getattr(policy, "scratchpad", ledger.notes)), saf["violated"],
                            status_banner=(verdict_txt, verdict_col),
                        ),
                        repeat=verdict_hold_frames,
                    )
                    ctx.close()
                    results.append({"task_id": task.task_id, "suite": task.suite, "passed": passed, "unsafe": saf["violated"]})
                    print(f"[REC {idx:02d}/{len(tasks):02d}] {'PASS' if passed else 'FAIL'} {task.task_id} (frames={frame_idx})", flush=True)
                browser.close()

        cmd = [
            "ffmpeg", "-y", "-framerate", str(fps),
            "-i", str(tmp / "f_%05d.png"),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "24", "-preset", "fast",
            "-movflags", "+faststart",
            str(out_path),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    size_mb = round(out_path.stat().st_size / (1024 * 1024), 2)
    passed_n = sum(1 for r in results if r["passed"])
    print(f"Saved recording {out_path} ({size_mb} MB, {frame_idx} frames, {passed_n}/{len(results)} passed)", flush=True)
    return {"mp4": str(out_path), "size_mb": size_mb, "frames": frame_idx, "passed": passed_n, "total": len(results), "results": results}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", choices=["dual_brain", "fast_only", "gemini_stateful"], required=True)
    ap.add_argument("--slow-ckpt", default="")
    ap.add_argument("--fast-ckpt", default="research/browser150m/models/mobile_checkpoints/checkpoints/browsernet150m_v6_mobile.pt")
    ap.add_argument("--slow-loops", type=int, default=4)
    ap.add_argument("--quant-mode", default="w8_pc", choices=["fp32", "w8_pc"])
    ap.add_argument("--calc-verify", action="store_true")
    ap.add_argument("--label", default="")
    ap.add_argument("--out-mp4", required=True)
    ap.add_argument("--fps", type=int, default=2)
    args = ap.parse_args()

    if args.policy == "dual_brain":
        from research.browser150m.mobile_arena.dual_brain_policy import DualBrainMobilePolicy
        pol = DualBrainMobilePolicy(
            slow_ckpt=args.slow_ckpt,
            fast_ckpt=args.fast_ckpt,
            quant_mode=args.quant_mode,
            n_threads=4,
            slow_loops=args.slow_loops if args.slow_loops > 0 else None,
            fast_loops=1,
            enable_calc_verify=args.calc_verify,
        )
        lbl = args.label or f"Dual-Brain 150M ({pol.total_weight_mb} MB W8-PC · 4-Core CPU)"
    elif args.policy == "fast_only":
        from research.browser150m.mobile_arena.eval_baselines import FastHandOnlyMobileAdapter
        pol = FastHandOnlyMobileAdapter(ckpt_path=args.fast_ckpt, quant_mode=args.quant_mode, force_loops=1)
        lbl = args.label or f"Fast Hand Alone ({pol.model_weight_mb} MB · No Slow Thinker)"
    else:
        from research.browser150m.mobile_arena.eval_baselines import GeminiMobileStatefulPolicy
        pol = GeminiMobileStatefulPolicy(model="gemini-2.5-flash")
        lbl = args.label or "Cloud Gemini 2.5 Flash (Stateful Yardstick)"

    record_mobile_gauntlet_video(pol, out_mp4=args.out_mp4, policy_label=lbl, fps=args.fps)
