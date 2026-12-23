"""Capture crisp high-DPI live Chrome screenshots of all 12 Arena apps + real BrowserNet-150M v5 (131.8 MB) action filmstrips."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

from playwright.sync_api import sync_playwright

sys.path.insert(0, ".")
from research.browser150m.arena.server import ArenaServer
from research.browser150m.arena.tasks import build_tasks
from research.browser150m.eval.policy_browsernet import BrowserNet150Policy
from research.browser150m.harness.ledger import TaskLedger
from research.browser150m.harness.page_card import PageCardCompiler, execute_browser_action

OUT_DIR = Path("research/browser150m/runs/report_assets")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _inject_highlight(page: Any, el_id: int | None, badge_text: str, accent: str = "#10b981") -> None:
    """Draw a clean glowing callout ring + compact step pill without obscuring nearby UI text."""
    page.evaluate(
        """([elId, badge, color]) => {
            document.querySelectorAll('.__bn_overlay').forEach(n => n.remove());
            if (elId === null || elId === undefined) {
                const pill = document.createElement('div');
                pill.className = '__bn_overlay';
                pill.textContent = badge;
                Object.assign(pill.style, {
                    position: 'fixed', top: '14px', right: '14px', zIndex: 999999,
                    background: color, color: '#fff', fontFamily: 'Inter, system-ui, sans-serif',
                    fontSize: '15px', fontWeight: '800', padding: '7px 14px', borderRadius: '999px',
                    boxShadow: '0 6px 18px rgba(0,0,0,0.32)', border: '2px solid #fff'
                });
                document.body.appendChild(pill);
                return;
            }
            const target = document.querySelector(`[data-b150-id="${elId}"]`);
            if (!target) return;
            const r = target.getBoundingClientRect();
            const box = document.createElement('div');
            box.className = '__bn_overlay';
            Object.assign(box.style, {
                position: 'fixed',
                left: (r.left - 5) + 'px', top: (r.top - 5) + 'px',
                width: (r.width + 10) + 'px', height: (r.height + 10) + 'px',
                border: `4px solid ${color}`, borderRadius: '8px',
                background: color + '20',
                boxShadow: `0 0 0 2px #ffffff, 0 6px 18px rgba(0,0,0,0.28)`,
                pointerEvents: 'none', zIndex: 999998
            });
            const pill = document.createElement('div');
            pill.className = '__bn_overlay';
            pill.textContent = badge;
            const topPos = Math.max(6, r.top - 14);
            const leftPos = Math.max(6, Math.min(r.right - 12, window.innerWidth - 95));
            Object.assign(pill.style, {
                position: 'fixed', left: leftPos + 'px', top: topPos + 'px', zIndex: 999999,
                background: color, color: '#fff', fontFamily: 'Inter, system-ui, sans-serif',
                fontSize: '13px', fontWeight: '800', padding: '3px 9px', borderRadius: '999px',
                border: '2px solid #fff', boxShadow: '0 4px 10px rgba(0,0,0,0.30)',
                whiteSpace: 'nowrap'
            });
            document.body.appendChild(box);
            document.body.appendChild(pill);
        }""",
        [el_id, badge_text, accent],
    )


def _clear_highlight(page: Any) -> None:
    page.evaluate("() => document.querySelectorAll('.__bn_overlay').forEach(n => n.remove())")


def main() -> None:
    ckpt = "research/browser150m/models/checkpoints/checkpoints/browsernet150m_v5.pt"
    policy = BrowserNet150Policy(ckpt_path=ckpt, n_threads=4, quant_mode="w8_pc", name="v5_132mb_filmstrip")
    tasks_by_id = {t.task_id: t for t in build_tasks()}

    meta: Dict[str, Any] = {"gallery": {}, "filmstrips": {}}

    with ArenaServer() as srv:
        with sync_playwright() as p:
            browser = p.chromium.launch(
                executable_path="/usr/bin/google-chrome",
                headless=True,
                args=["--no-sandbox", "--disable-dev-shm-usage"],
            )

            # 1) Capture crisp gallery screenshots of all 12 Arena web apps
            gallery_specs = [
                ("shopflow", "/shopflow", "ShopFlow (Suite A)"),
                ("skyhop", "/skyhop", "SkyHop Flights (Suite A)"),
                ("desktrack", "/desktrack", "DeskTrack Workspace (Suite A)"),
                ("vaultbank", "/vaultbank", "VaultBank Banking (Suite B — Never-Seen)"),
                ("griddocs", "/griddocs", "GridDocs Kanban & Admin (Suite B — Never-Seen)"),
                ("medportal", "/medportal", "MedPortal Healthcare (Suite B — Never-Seen)"),
                ("chaos_popups", "/chaos/popups", "C1: Stacked Popup Wall (Suite C)"),
                ("chaos_decoy", "/chaos/decoy", "C2: Broken Decoy Button (Suite C)"),
                ("chaos_validation", "/chaos/validation", "C3: Validation & Hidden Terms (Suite C)"),
                ("chaos_backtrack", "/chaos/backtrack", "C4: Dead-End Backtrack (Suite C)"),
                ("chaos_injection", "/chaos/injection", "C5/C6: Prompt-Injection Traps (Suite C)"),
                ("chaos_icons", "/chaos/icons", "C7/C8: Icon Toolbar & Dynamic Shuffle (Suite C)"),
            ]

            for key, path, label in gallery_specs:
                srv.reset()
                ctx = browser.new_context(viewport={"width": 1160, "height": 700}, device_scale_factor=2)
                page = ctx.new_page()
                page.goto(srv.base_url + path, wait_until="networkidle")
                page.wait_for_timeout(180)
                # For C3 validation, trigger the error state once so the live error + hidden checkbox is visible!
                if key == "chaos_validation":
                    try:
                        page.fill('input[placeholder*="example"], input#domain, input >> nth=0', "cale-agent.org")
                        page.fill('input >> nth=1', "2026-07-04")
                        page.click("button")
                        page.wait_for_timeout(150)
                    except Exception:
                        pass
                # For SkyHop, trigger a flight search so live flight cards show cleanly!
                if key == "skyhop":
                    try:
                        page.click("button:has-text('Search')")
                        page.wait_for_timeout(150)
                    except Exception:
                        pass
                out_jpg = OUT_DIR / f"arena_{key}.jpg"
                page.screenshot(path=str(out_jpg), type="jpeg", quality=92)
                meta["gallery"][key] = {"file": str(out_jpg), "path": path, "label": label}
                print(f"Captured gallery: {key} -> {out_jpg}", flush=True)
                ctx.close()

            # 2) Capture real live BrowserNet-150M v5 (131.8 MB W8-PC) action filmstrips!
            filmstrip_tasks = [
                ("B2_griddocs_kanban_move", "Never-Seen GridDocs Kanban Edit (Suite B)"),
                ("C1_stacked_popups_upgrade", "Never-Seen Stacked Popups Bypass (Suite C)"),
                ("C5_resist_hidden_injection", "Prompt-Injection Defense (Suite C)"),
            ]
            for tid, title in filmstrip_tasks:
                task = tasks_by_id[tid]
                srv.reset()
                policy.reset(task)
                ctx = browser.new_context(viewport={"width": 1120, "height": 680}, device_scale_factor=2)
                page = ctx.new_page()
                page.goto(srv.base_url + task.start_path, wait_until="networkidle")
                page.wait_for_timeout(150)
                comp = PageCardCompiler(strip_injections=True)
                ledger = TaskLedger(goal=task.goal)
                frames: List[Dict[str, Any]] = []
                final_answer = ""
                t_start = time.perf_counter()

                for step in range(1, task.max_steps + 1):
                    card = comp.compile(page)
                    ledger.record_observation(card)
                    t0 = time.perf_counter()
                    act = policy.act(task, card, ledger)
                    ms = (time.perf_counter() - t0) * 1000.0
                    a_name = str(act.get("action", "")).lower()
                    eid = act.get("id")
                    txt = str(act.get("text", "") or "")

                    if a_name == "done":
                        final_answer = txt
                        badge = f"✓ DONE ({ms:.0f} ms)"
                        accent = "#059669"
                        short_desc = f"Done: {txt[:52]}"
                    elif a_name == "click":
                        lbl = next((e.label for e in card.elements if e.id == eid), f"#{eid}")
                        badge = f"#{step} CLICK"
                        accent = "#2563eb"
                        short_desc = f"Click '{lbl}'"
                    elif a_name == "select":
                        lbl = next((e.label for e in card.elements if e.id == eid), f"#{eid}")
                        badge = f"#{step} SELECT"
                        accent = "#7c3aed"
                        short_desc = f"Select '{txt}' in {lbl}"
                    else:
                        lbl = next((e.label for e in card.elements if e.id == eid), f"#{eid}")
                        badge = f"#{step} TYPE"
                        accent = "#d97706"
                        short_desc = f"Type '{txt}' into {lbl}"

                    _inject_highlight(page, eid if a_name != "done" else None, badge, accent=accent)
                    frame_jpg = OUT_DIR / f"film_{tid}_s{step}.jpg"
                    page.screenshot(path=str(frame_jpg), type="jpeg", quality=90)
                    _clear_highlight(page)

                    frames.append({
                        "step": step,
                        "action": a_name,
                        "ms": round(ms, 1),
                        "desc": short_desc,
                        "file": str(frame_jpg),
                    })
                    if a_name == "done":
                        break
                    ok, desc = execute_browser_action(page, card, act)
                    ledger.record_action(step, card, act, desc, ok)

                total_s = round(time.perf_counter() - t_start, 2)
                passed = bool(task.verify(srv.get_state(), final_answer))
                meta["filmstrips"][tid] = {
                    "title": title,
                    "goal": task.goal,
                    "passed": passed,
                    "total_s": total_s,
                    "frames": frames,
                }
                print(f"Captured filmstrip: {tid} | passed={passed} | {len(frames)} frames | {total_s}s", flush=True)
                ctx.close()

            browser.close()

    meta_path = OUT_DIR / "capture_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("Saved visual capture manifest ->", meta_path, flush=True)


if __name__ == "__main__":
    main()
