# BrowserNet-150M: Live Nut-by-Nut Scoreboard

> **Hardware:** 4-core Intel Xeon CPU (`2.00 GHz`, AVX-512F/DQ/BW/VL, no VNNI), 15 GB RAM, real headless Google Chrome via Playwright.
> **Rule:** Every row below comes from a real saved JSON run in `research/browser150m/out/` with 100% deterministic programmatic verification — zero estimates and zero LLM judges.
> **Anti-Contamination Rule:** Never-Seen Suite B (`VaultBank`, `GridDocs`, `MedPortal`) and Chaos/Security Suite C (`Chaos*`) have **0% overlap** in all synthetic, live-Chrome, and DAgger training datasets (enforced automatically by `verify_zero_contamination` against `SUITE_BC_FORBIDDEN`).

---

## 1. Master Cold Zero-Shot Progression Table (30 Live Chrome Tasks)

| Rung / Build | Params (Weight RAM) | Input / Setup | Suite A (Core, 12) | **Suite B (Never-Seen, 10)** | **Suite C (Chaos & Security, 8)** | **Overall % (30)** | Median Click / Step (model) | Median `s/task` | JSON Evidence |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| **Rung 0 — Gemini 2.5 Flash (Raw HTML)** | Cloud Frontier | Raw HTML + ID map (no Page Card / shield / loop-breaker) | 58.3% (7/12) | 100.0% (10/10) | 87.5% (7/8) | **80.0%** (24/30) | 415.1 ms | 3.51 s | `out/rung0_gemini25_raw_html.json` |
| **Rung 1 — Gemini 2.5 Flash + Page Card (Nut 3b)** | Cloud Frontier | Page Card + Parent Context + Ledger + Shield + Strict Schema | 91.7% (11/12) | 80.0% (8/10) | 100.0% (8/8) | **90.0%** (27/30) | 462.2 ms | 3.12 s | `out/rung1_gemini25_page_card.json` |
| **Rung 1b — Gemini 3.6 Flash + Page Card (Nut 3b/3c)** | Cloud Frontier (Thinking) | Page Card + Parent & Leaf Context + Ledger + Strict Schema | 100.0% (12/12) | 100.0% (10/10) | 100.0% (8/8) | **100.0%** (30/30) | 1,798.0 ms | 9.47 s | `out/rung1_gemini36_page_card.json` |
| **Rung 1c — Stock SmolLM2-135M (4-Core CPU)** | 135M (`Q4_0` via Cale `libcale_llama.so`) | Page Card + Cale `constrain.py` JSON grammar | 0.0% (0/12) | 0.0% (0/10) | 12.5% (1/8) | **3.3%** (1/30) | 1,349.3 ms | 13.06 s | `out/rung1_smollm2_135m_4cpu.json` |
| **Rung 2 — BrowserNet-150M v1 (Toy Synth Only, 4-Core CPU)** | **136.4M** (legacy INT8) | 2T warm-start + 30→66L Condensed Looped Core + Direct Heads + Option-Trie (zero live-Chrome data) | 0.0% (0/12) | 0.0% (0/10) | 37.5% (3/8) | **10.0%** (3/30) | 521.9 ms *(2.48 loops)* | 7.12 s | `out/rung2_browsernet150m_v1_adapt.json` |
| **Rung 3a — BrowserNet-150M v2 Ep2 (Legacy Per-Tensor INT8)** | **136.4M** (212 MB qint8) | Per-tensor dynamic INT8 (corrupts SwiGLU outliers!) + Nut 4d/6d | 0.0% (0/12) | 20.0% (2/10) | 50.0% (4/8) | **20.0%** (6/30) | 495.9 ms | 5.10 s | `out/rung3_browsernet150m_v2_ep2.json` |
| **Rung 3c — BrowserNet-150M v2 Final (Clean FP32 AVX-512)** | **136.4M** (521 MB FP32) | Fixed per-tensor INT8 SwiGLU bug + suffix causal mask + live-Chrome v2 (`0%` B/C) | 91.7% (11/12) | 50.0% (5/10) | 87.5% (7/8) | **76.7%** (23/30) | 370 ms click / 504 ms all | 4.62 s | `out/rung3_browsernet150m_v2_final_fp32.json` |
| **Rung 4 — BrowserNet-150M v3 Ep2 (Shuffled Chips + Live DAgger)** | **136.4M** (521 MB FP32) | Warm-started from v2 + shuffled chips + Freeze toggle + 48-tok answers + 90-ep live DAgger (`0%` B/C) | 100.0% (12/12) | 90.0% (9/10) | 100.0% (8/8) | **96.7%** (29/30) | 394 ms click / 549 ms all | 3.63 s | `out/rung4_browsernet150m_v3_ep2_fp32.json` |
| **Rung 5 — BrowserNet-150M v4 Ep2 (Quiet-Done + Multi-Node Cards)** | **136.4M** (521 MB FP32) | Added quiet completions (`alerts=[]`) + multi-node Kanban cards (slashed B1/B2 to 5–7 steps, passed B2 blocked) | 100.0% (12/12) | 90.0% (9/10) | 75.0% (6/8) | **90.0%** (27/30) | 333 ms click / 554 ms all | 3.27 s | `out/rung5_browsernet150m_v4_ep2_fp32.json` |
| **Rung 5b — 50/50 Weight Soup (v3 Ep2 + v4 Ep2)** | **136.4M** (521 MB FP32) | Canonical midpoint in shared warm-start basin — first 100% sweep on Never-Seen Suite B! | 100.0% (12/12) | **100.0%** (10/10) | 87.5% (7/8) | **96.7%** (29/30) | 383 ms click / 560 ms all | 3.66 s | `out/rung5b_browsernet150m_v4_soup50_fp32.json` |
| **Rung 6 — BrowserNet-150M v5 (FP32, Adaptive 30→66L, 4-Core CPU)** | **136.4M** (521.2 MB FP32) | Single 1-epoch checkpoint from v3 Ep2 keeping all v3+v4 DAgger + quiet-done + multi-node cards + shuffled spam modals (`0%` B/C) | **100.0%** (12/12) | **100.0%** (10/10) | **100.0%** (8/8) | **100.0%** (30/30) | **385.1 ms click** / 561.0 ms all *(1.61 loops)* | **3.22 s** | `out/rung6_browsernet150m_v5_fp32.json` |
| **Rung 6b — BrowserNet-150M v5 (`131.8 MB` W8-PC AVX-512, 4-Core CPU)** | **136.4M** (**131.8 MB** W8-PC) | **4× smaller weights** via custom fused AVX-512 per-channel weight-only INT8 (`w8_avx512.cpp`) + Row-INT8 embeddings — **0% accuracy loss!** | **100.0%** (12/12) | **100.0%** (10/10) | **100.0%** (8/8) | **100.0%** (30/30) | **399.9 ms click** / 617.6 ms all *(1.61 loops)* | **3.14 s** | `out/rung6b_browsernet150m_v5_w8pc_132mb.json` |
| **Rung 6c — BrowserNet-150M v5 Pure Single-Pass (`L1 / 30L`, Zero Safety Nets)** | **136.4M** (521.2 MB FP32) | `--force-loops 1 --no-critic-boost`: fixed 30 layers, zero runtime repeat-click masking, zero critic fallback | **100.0%** (12/12) | **100.0%** (10/10) | **100.0%** (8/8) | **100.0%** (30/30) | **351.4 ms click** / 496.7 ms all *(1.00 loop)* | **2.94 s** | `out/abl_v5_L1_nobst_fp32.json` |

---

## 2. Warm Skill Cache Replay (Strictly Separate from Cold Zero-Shot!)

| Build | Mode | Tasks Passed | Cache Hit Rate | Median Model Time | Mean Model Time | Median Full Task (Live Chrome) | Speedup vs Gemini 3.6 Flash | JSON Evidence |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **Nut 6b — Semantic Skill Cache + v5 Fallback** | Warm replay anchored on `(url_path, kind, label)` with live 150M fallback on modals/errors/drifts | **100.0%** (30/30) | **91.7%** (154 hits / 14 live fallbacks) | **0.0 ms** | **61.6 ms** | **0.80 s** | **11.8× faster** (0.80 s vs 9.47 s) | `out/nut6b_v5_skill_cache_warm.json` |

---

## 3. Controlled Ablations & Nut-by-Nut Measured Deltas

- **Nut 2 (Condensed Looped Core Depth Ablation on Identical `v3 Ep2` & `v5` Weights):**
  - `v3 Ep2` Fixed 30L (`L1`, no critic boost): **96.7% (29/30)** | `378.1 ms` click | `3.74 s/task` (`out/abl_nut2_v3_ep2_L1_nobst_fp32.json`).
  - `v3 Ep2` Adaptive `30→66L` (`mean_loops=1.69`): **96.7% (29/30)** | `393.8 ms` click (`+15.7 ms` vs L1, **`-92.5 ms` vs L3**) | `3.63 s/task` (`out/rung4_browsernet150m_v3_ep2_fp32.json`).
  - `v3 Ep2` Fixed 66L (`L3`): **96.7% (29/30)** | `486.3 ms` click | `4.10 s/task` (`out/abl_nut2_v3_ep2_L3_fp32.json`).
  - `v5` Pure Single-Pass (`L1`, `--no-critic-boost`): **100.0% (30/30)** | `351.4 ms` click | **`2.94 s/task`** (`out/abl_v5_L1_nobst_fp32.json`).
  - **Honest verdict:** Adaptive halting saves `~92 ms/click` (`19%`) over fixed 66 layers while preserving 66-layer reasoning headroom, AND on our 30-task Arena the deep-loop-supervised 30-layer backbone (`v5`) already solves **30/30 natively** even with zero extra loops and zero runtime heuristics!
- **Nut 8d (SwiGLU-Safe Low-RAM CPU Compression — `out/nut8d_quant_parity_bench_v2.json` & `out/rung6b_browsernet150m_v5_w8pc_132mb.json`):**
  - **Root cause of legacy INT8 crash (`76.7% → 20.0%`):** PyTorch's dynamic `qint8` quantizes live activations per-tensor, crushing Llama SwiGLU outlier spikes (`ptr_cos = 0.933–0.938` even with per-channel weights!).
  - **Our fix (`w8_pc` + custom AVX-512 C++ kernel `model/w8_avx512.cpp`):** Per-output-channel weight-only INT8 + per-row INT8 embeddings with **full-precision activations** shrinks total weights **3.95× (`521.2 MB → 131.8 MB`)**, maintains **`0.99923` (`99.92%`)** logit parity, speeds up `done` text decoding (`1,203 ms → 1,051 ms` on `v5`!), and achieves the **exact same `30/30 (100.0%)`** on all 30 live Chrome tasks (`3.14 s/task`).
- **Nut 3 / 3b / 3c (Browser Page Card Compiler + Hit-Testing + Injection Shield):**
  - **5.2× to 15.0× smaller inputs** in **~7.6–8.2 ms median** (`out/nut3_page_card_audit.json`), real modal hit-testing (`C1`), prompt-injection sanitization (`C5`/`C6`), parent-card disambiguation (`+10%` on Gemini 2.5 Flash), and leaf-first structured extraction.
- **Nut 4c / 4d / 8b (Option-Trie `<select>`, Physical Action-Element Coupling, Static KV + Native GQA):**
  - Option-Trie `<select>` cuts dropdown decoding **3.6× (`311.7 ms → 85.6 ms`)** with 0% invalid options; Static KV + native GQA cut value decode **1.37× (`426 ms → 311.7 ms`)**.

---

## 4. Dead Ends, Surprises & Honest Untested Scope

- **Falsified — PyTorch Legacy Dynamic INT8 (`qint8` / `pc_int8_dyn`):** Dynamic activation quantization clips SwiGLU spikes (`ptr_cos = 0.933`, crashing `v2` from `76.7% → 20.0%`). Solved completely by `w8_pc` weight-only INT8 (`0.99923` parity, `30/30` on `v5`).
- **Falsified — Hybrid 4-Bit/8-Bit (`w4_safe`, `108.2 MB`):** Dropped logit similarity to `0.978` for saving only `23.6 MB` vs `131.8 MB` `w8_pc` — not worth it at 136M scale.
- **Falsified — Nut 1b Active-Vocab Shortlist (`1.03×`):** Negligible speedup (real bottleneck was KV `cat` + GQA `repeat_interleave`, solved by Nut 8b).
- **Falsified — ONNX Runtime 4-bit `MatMulNBits` on non-VNNI Xeon:** `416.1 ms` vs PyTorch FP32 `294 ms` (`out/nut8c_onnx_4bit_cpu_bench.json`); our fused AVX-512 `w8_pc` kernel beats ORT on both speed and RAM (`131.8 MB`).
- **Open / Still Untested Scope (disclosed plainly):**
  1. **Open-internet websites:** All `30/30` results are on our local deterministic 30-task Chrome Arena (12 core + 10 strictly never-seen VaultBank/GridDocs/MedPortal + 8 strictly never-seen chaos/security); arbitrary live open-web apps (OAuth logins, canvas/PDF viewers, infinite feeds, 50+ step sessions) are not yet benchmarked.
  2. **Cold-start disk-packed `w8_pc` RSS:** Total model weights in memory are verified at `131.8 MB`, while current process `peak_rss_mb` (`1,523.6 MB`) includes transiently loading the `546 MB` FP32 `.pt` file at startup before converting in-memory; serializing a direct `132 MB` pre-packed `w8_pc` checkpoint file will eliminate that startup spike.
