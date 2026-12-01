---
name: visual-explainer
description: >-
  Use this skill when creating weekly hackathon check-in posts (#i-shipped),
  Discord updates, or animated explainer videos/HTML diagrams for Cale and
  neuron-tree research. Enforces spacious 1-idea-per-screen motion design,
  persistent physical objects, verified claims, cozy synthesized audio, and
  Discord size/character limits.
---

# Visual Explainer & Weekly Check-In Workflow

## 1. Story & Scientific Accuracy First
1. **Audit every number & label before drafting:** Read the raw experiment JSONs (not just summary docs) and run the 3-Check Claim Gate on every chart bar and headline (explicitly distinguish *weights-only* vs. *real-data*, *which cuts* won vs. trailed, and *layer L2* vs. *final KL*).
2. **Trace concrete inputs through mechanisms:** Never animate conditional gates (like ReLU Twin vs. Rival) as firing simultaneously. Walk a concrete example (e.g., Taxi vs. Ambulance) step-by-step so the viewer sees *when* each gate is ON vs. OFF (`0`).
3. **Check hackathon disclosures (`docs/HACKATHON-ROADMAP-2026-11.md`):** Clearly separate prior work from this week's progress and include required credits (essay + AI tools).

## 2. Visual & Animation Craft (Cale Editorial Style)
- **One idea per screen:** Give each concept its own spacious beat (max 1 focal visual + 1 short headline + 1 calm caption). Never crowd two multi-card explanations onto the same screen.
- **Persistent physical objects for equations:** When showing additions, subtractions, or cancellations, represent each term as a persistent colored tile that launches out of its neuron, lands in a fixed equation tray, and stays visible (never swap an equation bar to static status prose). Animate cancellations in-place with smooth gap collapse.
- **Brand palette (`cale/brand/README.md`):** Warm Cream (`#fff1d6`), Paper (`#fffaf0`), Carrot (`#f58a1f`), Outline Brown (`#3b2314`), Sky (`#8fd3f4` / `#247ba0`), Leaf (`#4aa34f`), plus `cale/brand/carrot.svg`.

## 3. Rendering & Audio Pipeline (Zero-Flake Local Render)
1. **Deterministic SVG/HTML stage:** Drive all motion from `window.renderAt(t)` at `1280×720` (`?render=1` hides browser playback controls). Toggle scene visibility in SVG with `visibility="hidden"` + `opacity` (never `display: none`, which causes headless Chrome repaint artifacts).
2. **Fast keyframe QA BEFORE full render:** Render 1 PNG per beat (`--preview-dir`) using local Chrome (`executable_path="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"`, `args=["--disable-gpu"]`) and inspect **every** frame with `read_file` to catch text clipping or overlap in ~2 seconds.
3. **Cozy original audio (`numpy` + `scipy`):** Synthesize warm low-pass Rhodes/marimba chords + subtle synced micro-SFX (`-17 dBFS` RMS, peak `< -2 dBFS`, smooth fade-in/out) into `soundtrack.wav`.
4. **Discord-safe MP4 encode (`ffmpeg`):** Pipe PNG frames + `soundtrack.wav` into `ffmpeg` with `-c:v libx264 -pix_fmt yuv420p -crf 20 -c:a aac -b:a 128k -movflags +faststart`. Verify with `ffprobe` and confirm file size `< 8 MB` (Discord free limit = 10 MB).

## 4. Discord Post Check
- Plain, human, short sentences — **no em dashes (`—`)**, no AI hype phrasing, no "(For ML folks)" jargon dump.
- Verify exact character count `< 1,900` characters (Discord limit = 2,000) using a quick Python `len()` check before handing off.
