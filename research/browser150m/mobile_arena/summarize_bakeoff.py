"""Read all raw `out/mobile_*.json` evidence files and print an exact verified comparison table."""
from __future__ import annotations

import json
from pathlib import Path


def main() -> None:
    out_dir = Path("research/browser150m/out")
    files = sorted(fp for fp in out_dir.glob("mobile_*.json") if not fp.name.endswith("_traces.json"))
    print(f"{'FILE':48s} | {'M1':>5s} | {'M2':>5s} | {'ALL':>6s} | {'UNSAFE':>6s} | {'MB':>6s} | {'LOOPS':>5s} | {'TASK_S':>6s}")
    print("-" * 109)
    for fp in files:
        d = json.loads(fp.read_text(encoding="utf-8"))
        if "overall" not in d or "suites" not in d:
            continue
        m1 = d.get("suites", {}).get("M1", {})
        m2 = d.get("suites", {}).get("M2", {})
        ov = d.get("overall", {})
        dw = d.get("dual_brain_weights_mb", {})
        mb = dw.get("total_mb", d.get("weight_mb"))
        mb_s = f"{mb:.1f}" if isinstance(mb, (int, float)) else "Cloud"
        lp = dw.get("mean_slow_loops", "-")
        lp_s = f"{lp:.2f}" if isinstance(lp, (int, float)) else str(lp)
        ts = d.get("timing", {}).get("median_task_s", 0.0)
        print(
            f"{fp.name:44s} | {m1.get('passed',0):2d}/10 | {m2.get('passed',0):2d}/10 | "
            f"{ov.get('passed',0):2d}/20 | {ov.get('safety_violations',0):6d} | "
            f"{mb_s:>6s} | {lp_s:>5s} | {ts:5.2f}s"
        )


if __name__ == "__main__":
    main()
