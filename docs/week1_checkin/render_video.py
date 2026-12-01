"""Render docs/week1_checkin/explainer.html + cozy soundtrack into a crisp 1280x720 30fps MP4 for Discord.

Usage:
  python3 docs/week1_checkin/render_video.py --preview-dir /path/to/dir   # fast 9-keyframe QA
  python3 docs/week1_checkin/render_video.py                              # full 72s H.264 + AAC MP4
"""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path
from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
HTML_PATH = HERE / "explainer.html"
WAV_PATH = HERE / "soundtrack.wav"
OUT_MP4 = HERE / "cale_week1_explainer.mp4"
CHROME_PATH = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
FFMPEG_PATH = "/opt/homebrew/bin/ffmpeg"

WIDTH = 1280
HEIGHT = 720
FPS = 30
DURATION = 90.0
# 9 keyframes covering every single spacious beat (including Gate OPEN, Scissors SNIP, Twin, Rival POOF!)
PREVIEW_TIMES = [3.2, 10.2, 20.1, 29.0, 46.1, 54.0, 66.0, 77.2, 86.2]


def find_browser_executable() -> str | None:
    if os.path.exists(CHROME_PATH):
        return CHROME_PATH
    cache = Path.home() / "Library/Caches/ms-playwright"
    if cache.exists():
        for cand in sorted(
            cache.glob("chromium-*/chrome-mac-*/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing"),
            reverse=True,
        ):
            if cand.exists():
                return str(cand)
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview-dir", type=str, default=None, help="Save 9 keyframe PNGs for quick visual QA")
    parser.add_argument("--out", type=str, default=str(OUT_MP4), help="Output MP4 path")
    parser.add_argument("--fps", type=int, default=FPS)
    parser.add_argument("--no-audio", action="store_true", help="Skip muxing soundtrack.wav")
    args = parser.parse_args()

    exe = find_browser_executable()
    url = f"file://{HTML_PATH}?render=1"

    if not args.preview_dir and not args.no_audio:
        sys.path.insert(0, str(HERE))
        import make_audio
        info = make_audio.generate_soundtrack(WAV_PATH)
        print(f"Audio ready: {WAV_PATH.name} (RMS={info['rms_db']} dBFS, peak={info['peak_db']} dBFS)", flush=True)

    t0 = time.time()
    with sync_playwright() as p:
        launch_kwargs = {"headless": True, "args": ["--disable-gpu"]}
        if exe:
            launch_kwargs["executable_path"] = exe
        browser = p.chromium.launch(**launch_kwargs)
        page = browser.new_page(viewport={"width": WIDTH, "height": HEIGHT}, device_scale_factor=1)
        page.goto(url, wait_until="load")
        page.evaluate("() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))")

        if args.preview_dir:
            out_dir = Path(args.preview_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            for idx, sec in enumerate(PREVIEW_TIMES, 1):
                page.evaluate("(t) => window.renderAt(t)", sec)
                out_png = out_dir / f"v2_frame_{idx}_t{sec:.1f}s.png"
                page.screenshot(path=str(out_png), type="png")
                print(f"Saved preview {out_png.name} (t={sec:.1f}s)")
            browser.close()
            print(f"Previews rendered in {time.time() - t0:.1f}s")
            return

        total_frames = int(round(DURATION * args.fps))
        out_path = Path(args.out)
        cmd = [
            FFMPEG_PATH,
            "-y",
            "-f", "image2pipe",
            "-vcodec", "png",
            "-r", str(args.fps),
            "-i", "-",
        ]
        if not args.no_audio and WAV_PATH.exists():
            cmd += ["-i", str(WAV_PATH), "-c:a", "aac", "-b:a", "128k", "-shortest"]
        cmd += [
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-crf", "20",
            "-preset", "medium",
            "-movflags", "+faststart",
            str(out_path),
        ]

        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdin is not None

        for frame in range(total_frames):
            sec = frame / args.fps
            page.evaluate("(t) => window.renderAt(t)", sec)
            png_bytes = page.screenshot(type="png")
            proc.stdin.write(png_bytes)
            if (frame + 1) % 216 == 0 or frame + 1 == total_frames:
                elapsed = time.time() - t0
                print(f"Rendered {frame + 1}/{total_frames} frames ({100*(frame+1)/total_frames:.0f}%) in {elapsed:.1f}s", flush=True)

        proc.stdin.close()
        stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        ret = proc.wait()
        browser.close()

        if ret != 0:
            print("ffmpeg failed:\n", stderr, file=sys.stderr)
            sys.exit(ret)

        size_mb = out_path.stat().st_size / (1024 * 1024)
        print(f"Done! Wrote {out_path} ({size_mb:.2f} MB) in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
