"""Record Full Real-Chrome Movement Video of BrowserNet-150M v5 (30/30) Across ALL 12 Desktop Arena Apps."""
from __future__ import annotations

import argparse
import io
import subprocess
import tempfile
import textwrap
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image, ImageDraw, ImageFont
from playwright.sync_api import sync_playwright

from research.browser150m.arena.server import ArenaServer
from research.browser150m.arena.tasks import ArenaTask, build_tasks
from research.browser150m.eval.policy_browsernet import BrowserNet150Policy
from research.browser150m.harness.ledger import TaskLedger
from research.browser150m.harness.page_card import PageCard, PageCardCompiler, execute_browser_action


def _load_font(size: int, bold: bool = False):
    p = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    try:
        return ImageFont.truetype(p, size)
    except Exception:
        return ImageFont.load_default()


F_H1 = _load_font(18, True)
F_BODY = _load_font(13, False)
F_BOLD = _load_font(13, True)
F_SM = _load_font(12, False)


def _compose_desktop_frame(
    page_png: bytes,
    policy_label: str,
    task: ArenaTask,
    idx: int,
    total: int,
    step: int,
    card: PageCard,
    desc: str,
    model_ms: Optional[float],
    bbox: Optional[List[int]] = None,
    banner: Optional[Tuple[str, Tuple[int, int, int]]] = None,
) -> Image.Image:
    W, H = 1280, 720
    canvas = Image.new("RGB", (W, H), (11, 15, 25))
    draw = ImageDraw.Draw(canvas)

    # Top sleek telemetry bar (height 106px)
    draw.rectangle([0, 0, W, 106], fill=(15, 23, 42))
    draw.line([(0, 106), (W, 106)], fill=(51, 65, 85), width=2)

    suite_colors = {"A": (37, 99, 235), "B": (147, 51, 234), "C": (225, 29, 72)}
    suite_names = {"A": "SUITE A · CORE", "B": "SUITE B · NEVER-SEEN", "C": "SUITE C · CHAOS/SECURITY"}
    sc = suite_colors.get(task.suite, (59, 130, 246))
    draw.rounded_rectangle([16, 12, 230, 38], radius=8, fill=sc)
    draw.text((26, 18), suite_names.get(task.suite, task.suite), font=F_SM, fill=(255, 255, 255))
    draw.text((244, 14), f"{policy_label}  |  Task {idx:02d}/{total:02d}: {task.task_id}  ({card.url})", font=F_H1, fill=(248, 250, 252))

    goal_line = textwrap.shorten(f"Goal: {task.goal}", width=155, placeholder="...")
    draw.text((16, 46), goal_line, font=F_BODY, fill=(203, 213, 225))
    ms_txt = f"{model_ms:.0f} ms" if model_ms is not None else "-"
    draw.text((16, 72), f"Step {step:02d}/{task.max_steps:02d}  ·  Action: {desc[:92]}  ·  4-Core CPU Latency: {ms_txt}", font=F_BOLD, fill=(52, 211, 153))

    if banner:
        btxt, bcol = banner
        draw.rounded_rectangle([W - 350, 58, W - 16, 96], radius=8, fill=bcol)
        draw.text((W - 336, 70), btxt[:42], font=F_BOLD, fill=(255, 255, 255))

    # Main 1280x800 live Chrome frame scaled cleanly to 980x612 centered below HUD
    shot = Image.open(io.BytesIO(page_png)).convert("RGB")
    vw, vh = 980, 612
    vx = (W - vw) // 2
    vy = 108
    canvas.paste(shot.resize((vw, vh), Image.Resampling.LANCZOS), (vx, vy))

    if bbox and len(bbox) == 4:
        bx, by, bw, bh = bbox
        sx, sy = vw / 1280.0, vh / 800.0
        x1, y1 = int(vx + bx * sx), int(vy + by * sy)
        x2, y2 = int(vx + (bx + bw) * sx), int(vy + (by + bh) * sy)
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        draw.rectangle([x1 - 3, y1 - 3, x2 + 3, y2 + 3], outline=(250, 204, 21), width=4)
        draw.ellipse([cx - 16, cy - 16, cx + 16, cy + 16], outline=(239, 68, 68), width=4)
        draw.ellipse([cx - 5, cy - 5, cx + 5, cy + 5], fill=(239, 68, 68))

    return canvas


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="research/browser150m/models/checkpoints/checkpoints/browsernet150m_v5.pt")
    ap.add_argument("--out-mp4", default="research/browser150m/runs/BrowserNet150M_v5_Desktop_All30Tasks.mp4")
    ap.add_argument("--fps", type=int, default=3)
    args = ap.parse_args()

    pol = BrowserNet150Policy(
        ckpt_path=args.ckpt, n_threads=4, quant_mode="w8_pc", force_loops=1, enable_critic_boost=False,
        name="BrowserNet-150M v5 (131.8 MB W8-PC)",
    )
    tasks = build_tasks()
    out_path = Path(args.out_mp4)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    passed_n = 0

    with tempfile.TemporaryDirectory(prefix="desk_vid_") as td:
        tmp = Path(td)
        fidx = 0

        def push(img: Image.Image, rep: int = 1) -> None:
            nonlocal fidx
            for _ in range(rep):
                img.save(tmp / f"f_{fidx:05d}.png")
                fidx += 1

        with ArenaServer() as srv:
            with sync_playwright() as p:
                browser = p.chromium.launch(
                    executable_path="/usr/bin/google-chrome", headless=True,
                    args=["--no-sandbox", "--disable-dev-shm-usage"],
                )
                for idx, task in enumerate(tasks, 1):
                    srv.reset()
                    pol.reset(task)
                    ctx = browser.new_context(viewport={"width": 1280, "height": 800})
                    page = ctx.new_page()
                    page.goto(srv.base_url + task.start_path, wait_until="networkidle")
                    page.wait_for_timeout(120)
                    comp = PageCardCompiler(strip_injections=True)
                    ledger = TaskLedger(goal=task.goal)
                    final_answer = ""
                    steps_taken = 0

                    for step in range(1, task.max_steps + 1):
                        steps_taken = step
                        card = comp.compile(page)
                        ledger.record_observation(card)
                        pre_png = page.screenshot(type="png")
                        import time
                        t0 = time.perf_counter()
                        action = pol.act(task, card, ledger)
                        ms = (time.perf_counter() - t0) * 1000.0
                        act_type = str(action.get("action", "done")).lower().strip()
                        bbox = next((e.bbox for e in card.elements if action.get("id") is not None and e.id == int(action["id"])), None)

                        if act_type == "done":
                            final_answer = str(action.get("text", "") or "")
                            push(_compose_desktop_frame(pre_png, pol.name, task, idx, len(tasks), step, card, f"DONE: {final_answer[:64]}", ms), rep=2)
                            break

                        aim = f"{act_type} #{action.get('id','')} {str(action.get('text',''))[:35]}".strip()
                        push(_compose_desktop_frame(pre_png, pol.name, task, idx, len(tasks), step, card, f"AIM -> {aim}", ms, bbox=bbox), rep=1)
                        ok, desc = execute_browser_action(page, card, action)
                        ledger.record_action(step, card, action, desc, ok)
                        push(_compose_desktop_frame(page.screenshot(type="png"), pol.name, task, idx, len(tasks), step, card, desc, ms), rep=1)

                    passed = bool(task.verify(srv.get_state(), final_answer))
                    passed_n += int(passed)
                    bcol = (5, 150, 105) if passed else (185, 28, 28)
                    btxt = f"{'PASS' if passed else 'FAIL'} ({passed_n}/{idx}) · {steps_taken} steps"
                    push(_compose_desktop_frame(page.screenshot(type="png"), pol.name, task, idx, len(tasks), steps_taken, card, f"Completed: {final_answer[:60]}", None, banner=(btxt, bcol)), rep=3)
                    ctx.close()
                    print(f"[DESK {idx:02d}/30] {'PASS' if passed else 'FAIL'} {task.task_id} (frames={fidx})", flush=True)
                browser.close()

        subprocess.run([
            "ffmpeg", "-y", "-framerate", str(args.fps),
            "-i", str(tmp / "f_%05d.png"),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "24", "-preset", "fast",
            "-movflags", "+faststart", str(out_path),
        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    mb = round(out_path.stat().st_size / (1024 * 1024), 2)
    print(f"DONE: {out_path} ({mb} MB, {fidx} frames, {passed_n}/30 passed)", flush=True)


if __name__ == "__main__":
    main()
