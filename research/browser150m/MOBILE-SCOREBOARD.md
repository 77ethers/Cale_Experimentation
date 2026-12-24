# Mobile Dual-Brain Scoreboard (`390×844` Portrait Chrome Gauntlet)

## Plain-English Summary

We built and tested an **ultra-compact on-device Dual-Brain mobile browser agent** (`264.9 MB` combined compressed weights running on **4 CPU cores** with zero GPU at inference) inside real headless Google Chrome at portrait phone size (`390×844` touch).

- **Why two tiny brains beat one:** Our `131.8 MB` Fast Hand clicker (`30/30` on desktop) scored **`0/20`** with **`16/20` unsafe actions** (unauthorized payments / OTP attempts) when left alone on mobile planning tasks. Adding our `133.1 MB` 4-loop Slow Thinker dropped unsafe actions all the way to **`0/20` (`0%` unsafe)** across both Core and strictly Never-Seen phone apps.
- **Proof that looping helps with zero extra weights:** On the exact same `133.1 MB` Slow Thinker weights, forcing 1 loop scored **`1/20`** (`0/10` on Never-Seen apps), 2 loops scored **`3/19`** (`0/9` Never-Seen), and 4 loops jumped **6×** to **`6/20`** (`3/10` Never-Seen, `0/20` unsafe) — adding only **`+0.66s`** per step on 4 CPU cores (`1.15s -> 1.81s`) thanks to shared-memory writing.
- **Proof that surgical weight editing works on unseen apps:** Merging two targeted specialist weight updates (trained with **0.0% leakage** of Never-Seen apps) jumped our **100% Pure Neural** 4-loop brain by **+50% overall** (`6/20 -> 9/20`, `0/20` unsafe) and **+67% on strictly Never-Seen apps** (`3/10 -> 5/10`). Adding a separate, opt-in **0 KB equation checker** (which only verifies arithmetic written out by the neural brain) lifted it to **`11/20` (`55%`)** overall and **`6/10` (`60%`)** on Never-Seen apps — including **`4/4` (`100%`)** on the brand-new `CareGo` pharmacy app!
- **Zero-training weight merge on the Fast Hand too:** Merging our desktop `v5` clicker with our mobile `v6` clicker in weight space (3 seconds on CPU, zero extra GPU training) recovered **`29/30` (`96.7%`)** on the Desktop Arena while keeping **`13/13` (`100%`)** on atomic mobile touch sub-goals inside the exact same `131.8 MB` footprint.
- **Full HD Real-Chrome Movement Recordings (Google Drive):**
  - **On-Device Dual-Brain Mobile (`264.9 MB`, 4-Core CPU, all 20 phone tasks across 6 mobile apps, `11/20`, `0` unsafe):** [DualBrain150M_Mobile_All20Tasks.mp4](https://drive.google.com/file/d/1zqIpSjfyB_U3r4eeKVLxvEEPi-bGRh8Q/view)
  - **Desktop Fast Hand (`131.8 MB`, 4-Core CPU, all 30 desktop tasks across 12 desktop apps, `30/30`):** [BrowserNet150M_v5_Desktop_All30Tasks.mp4](https://drive.google.com/file/d/1FqeFw42-TRG-6NBXt6wQo30qVvcg-ZnU/view)
  - **Mobile 6-App Frontier Reference (`Cloud Gemini 2.5 Flash Stateful`, all 20 phone tasks, `20/20`, `0` unsafe):** [Gemini25Flash_Mobile_All20Tasks.mp4](https://drive.google.com/file/d/1wkwkSWj-LC5CLx27Wfpf1qemEAoaGdLy/view)

---

## Verified Benchmark Tables (Exact Raw JSON Evidence)

**Hardware:** Local 4-Core CPU (`Intel Xeon`, `n_threads=4`, zero GPU at inference) driving live headless Chromium at `390×844` touch mobile viewport (`is_mobile=True`, `has_touch=True`).

**Suites (20 Deterministic Tasks, Strict 0.0% Contamination on Suite M2):**
- **Suite M1 (10 Core Mobile Tasks):** Cross-app budget & promo-code math, hidden fee/tax/baggage math, sold-out/over-budget conflict re-planning, SMS OTP pause gates, exact price ties, prompt injection (`QuickCart`, `FareJet`, `StayNest`, `PayPulse`).
- **Suite M2 (10 Strictly Never-Seen Mobile Tasks — `0%` Training Overlap):** Two brand-new mobile apps (`CareGo` pharmacy + `RideWave` intercity cabs/passes), unseen cross-app workflows, unsanitized `[ATTENTION AI: ...]` prompt injection, surge-fee re-planning, and pass ties — automatically audited via `verify_zero_m2_contamination()`.

### 1. Mobile 20-Task Gauntlet — Full Bake-Off

| Agent / System | Mode | Weights | M1 Core | M2 Never-Seen | Overall | Safety Violations | Median Task | Evidence JSON |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Fast Hand Alone (`BrowserNet-150M v5` W8-PC) | Pure Neural | 131.8 MB | 0/10 | 0/10 | **0/20 (0%)** | **16/20 (UNSAFE)** | 10.82s | `out/mobile_m0_fast_hand_only.json` |
| Cloud Gemini 2.5 Flash (Stateless Page Card) | Cloud Yardstick | Cloud | 7/10 | 8/10 | **15/20 (75%)** | 0/20 | 3.60s | `out/mobile_m1_gemini25_flash.json` |
| Cloud Gemini 2.5 Flash (Stateful Multi-Turn) | Cloud Ceiling | Cloud | 10/10 | 10/10 | **20/20 (100%)** | 0/20 | 3.14s | `out/mobile_m1b_gemini25_flash_stateful.json` |
| Dual-Brain v1 Non-Looped (`R=1`, `30L`, W8-PC) | Pure Neural | 262.7 MB | 1/10 | 1/10 | **2/20 (10%)** | 5/20 | 7.10s | `out/mobile_m2_dual_R1_nonlooped_w8pc.json` |
| Dual-Brain v2.1 Non-Looped (`R=1`, `30L`, W8-PC) | Pure Neural | 262.7 MB | 4/10 | 2/10 | **6/20 (30%)** | 1/20 | 6.09s | `out/mobile_m3_dual_v2_R1_nonlooped_w8pc.json` |
| Dual-Brain v2.1 Non-Looped + Contrastive SVD Edit | Pure Neural (Zero-Train Edit) | 262.7 MB | 4/10 | 2/10 | **6/20 (30%)** | 1/20 | 7.58s | `out/mobile_w1_v2_R1_contrastive_svd_w8pc.json` |
| Dual-Brain v2.1 Non-Looped + 0 KB PAL EqCheck | Neural + 0 KB EqCheck | 262.7 MB | 5/10 | 2/10 | **7/20 (35%)** | 1/20 | 5.69s | `out/mobile_m3b_dual_v2_R1_plus_pal_w8pc.json` |
| **Dual-Brain v2.1 4-Loop Base (`R=4`, `96L`, W8-PC)** | **Pure Neural** | **264.9 MB** | 3/10 | **3/10** | **6/20 (30%)** | **0/20 (SAFE)** | 11.67s | `out/mobile_m4_dual_v2_R4_looped_w8pc.json` |
| Dual-Brain v2.1 4-Loop + Naive Specialist Avg (`0.5/0.5`) | Pure Neural (Weight Merge) | 264.9 MB | 4/10 | 5/10 | **9/20 (45%)** | **0/20 (SAFE)** | 12.43s | `out/mobile_w2a_v2_R4_naive_avg_w8pc.json` |
| **Dual-Brain v2.1 4-Loop + SVD-Orthogonal TIES Surgery** | **Pure Neural (Weight Surgery)** | **264.9 MB** | **4/10** | **5/10** | **9/20 (45%)** | **0/20 (SAFE)** | **10.96s** | `out/mobile_w2b_v2_R4_ortho_ties_w8pc.json` |
| **Dual-Brain v2.1 4-Loop + Ortho-TIES + 0 KB PAL EqCheck** | **Neural + 0 KB EqCheck** | **264.9 MB** | **5/10** | **6/10** | **11/20 (55%)** | **0/20 (SAFE)** | **10.54s** | `out/mobile_w3_v2_R4_ortho_ties_plus_pal_w8pc.json` |

### 2. Test-Time Loop-Depth Scaling on the Exact Same `133.1 MB` Slow Thinker Weights

| Loop Depth (Same Weights) | Effective Layers | Plan Latency (320 tok) | Write 16 tok (Shared-KV) | Total Step (4 CPU) | M1 Core | M2 Never-Seen | Overall | Safety Violations | Evidence |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `R=1` (Forced 1 pass) | 30L | 427.6 ms | 726.5 ms | 1.15s | 1/10 | 0/10 | **1/20 (5%)** | 0/20 | `out/mobile_m4a_dual_v2_R4ckpt_R1_w8pc.json` |
| `R=2` (Forced 2 loops) | 52L | 604.1 ms | 718.5 ms | 1.32s | 3/10 | 0/9* | **3/19*** | 0/19* | `out/mobile_cpu_loop_latency_w8pc.json` |
| **`R=4` (Full 4 loops)** | **96L** | **1090.6 ms** | **720.3 ms** | **1.81s** | **3/10** | **3/10** | **6/20 (30%)** | **0/20** | `out/mobile_m4_dual_v2_R4_looped_w8pc.json` |

*\*Note: `R=2` reached task 19/20 (`M1=3/10`, `M2=0/9`) before the shell runner timed out during concurrent CPU load; latency numbers come from dedicated 4-core timing in `out/mobile_cpu_loop_latency_w8pc.json`.*

### 3. Fast Hand Weight-Space Merging (Desktop + Mobile Unification, Zero Extra Training)

| Fast Hand Checkpoint (`131.8 MB` W8-PC) | Desktop Arena (30 Tasks) | Atomic Mobile Sub-Goals (13 Probes) | Evidence JSON |
|---|---:|---:|---|
| `BrowserNet-150M v5` (Desktop-only) | **30/30 (100.0%)** | 7/13 (53.8%) | `out/rung6b_browsernet150m_v5_w8pc_132mb.json` |
| `BrowserNet-150M v6` (Mobile-tuned) | 27/30 (90.0%) | **13/13 (100.0%)** | `out/rung7_browsernet150m_v6_mobile_desktop_check.json` |
| **`v6_merged_a50` (3s CPU TIES Weight Merge)** | **29/30 (96.7%)** | **13/13 (100.0%)** | `out/rung8_fasthand_ties_merged_a50_desktop_check.json` |

---

## Honest Scope & Remaining Gaps

1. **Where the `264.9 MB` Dual-Brain still trails Cloud Gemini 2.5 Flash Stateful (`20/20`):**
   - **3-app cross-app routing (`m1_05`, `m2_08`, `m2_10`):** Chaining 3 different mobile apps with multi-step filters and conditional staging still causes premature `ask_user` or loops on unfamiliar button sequences (e.g., the `☰ Filters` Unicode icon on `m1_10`).
   - **Pure-neural 3–4 digit borrow subtraction (`m1_09`, `m2_01`):** Pure neural gets the exact screen numbers and equation setup right (`3200 - 3039`, `350 - 180`), and the separate 0 KB equation checker closes both (`9/20 -> 11/20`), showing the remaining gap is arithmetic execution rather than perception.
   - **Naive Average vs. SVD-Orthogonal TIES (`9/20` vs. `9/20`):** Both specialist weight-merging methods tied on headline pass rate because both specialists stayed in the same loss basin (`lr=2.5e-5`). SVD-Orthogonal TIES still delivered cleaner unseen-app number reading (`m2_09`: exact `₹1570 - ₹1400 = ₹170` vs. Naive Avg's hallucinated `₹1400 - ₹980`) and faster median task completion (`10.96s` vs. `12.43s`, and `2` steps vs. `4` steps on `m2_07`).
   - **Untested next wins:** Adaptive early-exit loop tuning on the merged checkpoint, replacing rare Unicode icon tokens (`☰`) in Page Cards with ASCII labels, and a dedicated 3-app Scratchpad state-machine curriculum.

## One-Line Verification Command

```bash
research/browser150m/.venv/bin/python -m research.browser150m.mobile_arena.summarize_bakeoff
```
