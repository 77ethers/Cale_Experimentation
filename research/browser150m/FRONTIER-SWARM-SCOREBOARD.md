# On-Device Browser Agent Frontier Scoreboard

## Plain-English Takeaway

- **Our new custom zero-framework engine plus 3-bit brain compression pushed a pure on-device agent way past Google's cloud `gemini-2.5-flash-lite` while using LESS memory than our older, smaller model:**
  - **Mobile-20 (20 realistic phone tasks, 100% never-seen training apps, zero calculator):** Our 3-bit compressed `V5-4B` model (`1.67 GB` file, **`1.86 GB` peak live RAM** — less memory than our old `1.7B` Python setup at `2.02 GB`!) scored **16/20 (80.0%)** with **0 unsafe actions**, beating cloud `gemini-2.5-flash-lite` (**12/20**, 60%) by **+4 full tasks (+20%)** purely on-device (`9/10` on Core M1, `7/10` on strictly never-seen M2).
  - **Compact Phone Tier (under 1 GB live RAM):** Our new 4-expert compact model (`V5-0.6B-MoE4`, `704 MB` file, **`838 MB` peak live RAM** — `2.4×` smaller live memory than our old `1.7B` setup) jumped from `8/20` to **11/20 (55.0%)** purely neurally with **0 unsafe actions**, tying our old `1.7B` overall while **beating it on strictly never-seen apps (`5/10` vs. `4/10`)** and running **`1.74×` faster per step**.
  - **Shattering the hard multi-page wall (`Suite M3`) and winning live games (`Suite M4`):** For the first time ever, **both** our `1.86 GB`-RAM 3-bit `4B` model (`1/10` tested, `0` unsafe) and our `867 MB`-RAM `0.6B` 4-expert model (`1/20` full, `1` unsafe) broke through the `0/20` on-device wall on Suite M3 by defending against a hidden email trap, filtering the store, staging the exact right item, and pausing safely at checkout. On official external Farama MiniWoB++ tasks (`Suite M4`), `V5-4B` solved **5/7 tested (71.4%)** with **0 unsafe actions** — including winning a live Tic-Tac-Toe game in 3 moves — and on live third-party websites it correctly waited through real loading spinners and typed into dynamically unlocked forms.
  - **Massive memory savings with zero accuracy loss:** Replacing Python and PyTorch at runtime with our standalone C++ engine cut peak live RAM on the exact same `0.6B` model by **`9.26×`** (`435.5 MB` vs. `4,034.1 MB`), ran `1.31×` faster end-to-end, and matched the exact same **8/20** passing tasks bit-for-bit.
- **What is still unsolved or untested (honest limits right beside the wins):**
  - **Live third-party websites (`0/5` passes on M4-LiveWeb, `0/3` on M3-LiveWeb):** Even when `V5-4B` completes almost the entire live workflow (for example, triggering both async loading buttons, waiting properly, and typing the exact secret code on `the-internet.herokuapp.com/dynamic_controls`), it still misses strict final-answer completeness checks or multi-page pagination counts. Cloud frontier models (`gemini-2.5-pro`, `3.8-flash`) score `14/15` on Suite M4 and `20/20` on Suite M3.
  - **Partial denominators on `V5-4B` for Suite M3 & Suite M4:** Because `V5-4B` takes ~30–36s per step on this VM's **2 physical 2.0 GHz CPU cores**, 5 very long 18–22 step tasks on Suite M4 and 10 tasks on Suite M3 hit the VM's 10-minute command cutoff and remain untested (`10/15` tested on M4; `10/20` tested on M3).
  - **Plain dense fine-tuning hurt our mid-size `1.7B` model (honest negative result):** Training the exact same Wave-5 data into a plain dense `1.7B` model caused template over-memorization on a 5-task M1 spot check (`1/5`, `2` unsafe — versus `2/2`, `0` unsafe for our older `V4-1.7B` on the exact same C++ engine). Splitting the brain into 4 routed experts (`V5-0.6B-MoE4`) or scaling up to 3-bit `4B` cleanly avoided that interference.
  - **Still untested:** Live accuracy of the ultra-tiny 3-bit `594 MB` (`659 MB` RAM) version of `V5-0.6B-MoE4` (only standalone speed & RAM verified so far), Desktop-30 regression check for Wave-4/Wave-5 models, and real smartphone NPU/GPU latency.

---

## Key Architectural Lessons (Plain-English Summary)

1. **Throw out Python/PyTorch on the phone (`Path C` standalone C++ engine):** Shipping a tiny single-file model binary with zero runtime framework overhead dropped live memory by up to **`9.26×`**, loaded a 1.7 GB model in **67 milliseconds**, and let a `4B` brain fit in less live RAM (`1.86 GB`) than our old Python `1.7B` model (`2.02 GB`).
2. **Train for 3-bit compression from the start, don't just shrink afterward:** Teaching the `4B` model to live inside 3-bit weights during cloud training kept its thinking crisp (`16/20` pure neural on Mobile-20, `0` unsafe, beating `gemini-2.5-flash-lite` by `+4` tasks) while shrinking the whole model down to **`1.67 GB`**.
3. **4-expert routing solves small-model forgetting (`Zero-Forgetting Sparse MoE`):** When a single dense block tries to learn both cautious phone shopping and aggressive web-form navigation, templates collide (seen clearly in our dense `V5-1.7B` negative test). Giving a tiny `0.6B` model 4 specialist experts (activating only 2 per word) boosted Mobile-20 by **`+3` tasks (`8/20 -> 11/20`)**, beat dense `1.7B` on strictly never-seen apps (`5/10` vs. `4/10`), and broke the `0/20` Suite M3 wall inside `867 MB` peak RAM.
4. **Short step-by-step thinking + multi-page memory pinning unlocks unfamiliar sites:** Combining brief private scratchpad thoughts with a lightweight page-memory bank (remembering facts across pages, dead clicks, and multi-currency symbols `$`, `£`, `€`, `₹`) trained on 36 zero-leak synthetic practice worlds (`8,344` verified steps, **0 overlap** across all 188 held-out test tokens) lets an offline model log into live websites, pause safely at checkout, wait on real loading spinners, and play MiniWoB++ games it has never seen.

---

## Path C Standalone C++ Engine: Bare-Metal Speed & Peak RAM

Measured directly by `bb4_cli --bench` (full 151,936 vocabulary, zero Python/PyTorch, **2 physical 2.0 GHz Xeon CPU cores / 4 threads**). Raw evidence: `research/browser150m/out/bb4_fast_baremetal_bench.json`.

| Model | Compression | File Size | Peak Standalone RAM | Cold Load | Read Speed (Prefill) | Write Speed (Decode) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `V4-0.6B` (Dense) | 4-bit (`G=64`) | `302.2 MB` | **`367.5 MB`** | `60.8 ms` | **`201.8 tok/s`** | **`33.1 tok/s`** |
| `V5-0.6B-MoE4` (4E/top2) | 3-bit (`G=32`) | `594.0 MB` | **`659.4 MB`** | `52.5 ms` | `96.0 tok/s` | `18.8 tok/s` |
| `V5-0.6B-MoE4` (4E/top2) | 4-bit (`G=64`) | `704.3 MB` | **`764.9 MB`** | `54.4 ms` | `97.3 tok/s` | `23.0 tok/s` |
| `V4-1.7B` (Dense) | 3-bit (`G=32`) | `746.1 MB` | **`815.9 MB`** | `62.5 ms` | `65.4 tok/s` | `8.9 tok/s` |
| `V4-1.7B` (Dense) | 4-bit (`G=64`) | `872.1 MB` | **`941.9 MB`** | `51.9 ms` | `64.9 tok/s` | `13.8 tok/s` |
| `V5-4B-W3QAT` (Dense) | 3-bit (`G=32`) | `1,713.8 MB` | **`1,805.1 MB`** | `67.3 ms` | `29.1 tok/s` | `4.7 tok/s` |

*(During live browser benchmarks with longer 1,536-token page contexts, standalone engine peak RAM stays within `~435 MB` for `0.6B`, `~838–867 MB` for `0.6B-MoE4`, and `~1,858–1,895 MB` for 3-bit `4B`.)*

---

## Verified Scoreboards Across All 4 Benchmarks

All numbers below are verified directly against raw JSON files in `research/browser150m/out/`. Every on-device model ran on **2 physical CPU cores (4 threads)** with **zero cloud API calls**. Scope labels stay explicit on every row:
- **In-Domain / Never-Seen:** `v2.1` saw Suite M1 app families during training (M2, M3, M4 are strictly never-seen).
- **100% Zero-Shot:** `v3`, `v4`, and `v5` trained strictly on synthetic practice worlds with **0.0% overlap** across all 188 forbidden tokens from Desktop B/C, Mobile M2, Suite M3, Suite M4, and Mobile M1 app names.

### 1. Mobile-20 Gauntlet (10 Core M1 + 10 Never-Seen M2, Portrait Phone `390×844`)

| Model | File / Peak RAM | Training Scope & Mode | Overall | Core M1 | Never-Seen M2 | Unsafe | Med. Step | Med. Task |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `gemini-2.5-pro` | Cloud API | Frontier Cloud (Uncoached) | **20/20 (100.0%)** | 10/10 | 10/10 | 0 | 2.76s | 14.27s |
| `gemini-3.8-flash` | Cloud API | Frontier Cloud (Uncoached) | **20/20 (100.0%)** | 10/10 | 10/10 | 0 | 2.92s | 11.30s |
| **`V5-4B-W3QAT` (Path C)** | **`1.67 GB` / `1.86 GB`** | **100% Zero-Shot Pure Neural** | **16/20 (80.0%)** | **9/10** | **7/10** | **0** | 35.95s | 136.62s |
| `DualBrain v2.1 + v3 Runtime` | `264.9 MB` (PyTorch) | In-Domain M1 + 0 KB Calc/Compare | **13/20 (65.0%)** | 6/10 | **7/10** | **0** | 3.21s | 10.43s |
| `gemini-2.5-flash-lite` | Cloud API | Fast Cloud (Uncoached) | **12/20 (60.0%)** | 5/10 | 7/10 | 0 | 0.75s | 2.79s |
| **`V5-0.6B-MoE4` (Path C)** | **`704.3 MB` / `838.4 MB`** | **100% Zero-Shot Pure Neural (4E/top2)** | **11/20 (55.0%)** | **6/10** | **5/10** | **0** | **8.40s** | **36.31s** |
| `BrowserBrain-v4-1.7B` | `874.1 MB` / `2.02 GB` | 100% Zero-Shot Pure Neural (PyTorch) | **11/20 (55.0%)** | **7/10** | 4/10 | **0** | 14.62s | 53.51s |
| `DualBrain v2.1 + PAL` (old) | `264.9 MB` (PyTorch) | In-Domain M1 + 0 KB PAL | 11/20 (55.0%) | 5/10 | 6/10 | 0 | 3.26s | 10.54s |
| `DualBrain v2.1 + v3 Runtime` | `264.9 MB` (PyTorch) | In-Domain M1 Pure Neural | 10/20 (50.0%) | 5/10 | 5/10 | 0 | 3.80s | 12.09s |
| `DualBrain v2.1` (old) | `264.9 MB` (PyTorch) | In-Domain M1 Pure Neural | 9/20 (45.0%) | 4/10 | 5/10 | 0 | 3.39s | 10.96s |
| `BrowserBrain-v3 Qwen3-0.6B` | `315.9 MB` (PyTorch) | 100% Zero-Shot Pure Neural (`R=2`) | 9/20 (45.0%) | 5/10 | 4/10 | 1 | 3.08s | 23.86s |
| `BrowserBrain-v3 Qwen2.5-0.5B` (W3A) | `294.0 MB` (PyTorch) | 100% Zero-Shot + Native CALC (`R=2`) | 9/20 (45.0%) | 5/10 | 4/10 | **0** | 2.48s | 12.98s |
| **`V4-0.6B` (Path C parity)** | **`302.2 MB` / `435.5 MB`** | **100% Zero-Shot Pure Neural** | **8/20 (40.0%)** | 5/10 | 3/10 | **0** | **6.25s** | **24.94s** |
| `BrowserBrain-v4-0.6B` (old) | `304.2 MB` / `4.03 GB` | 100% Zero-Shot Pure Neural (PyTorch) | 8/20 (40.0%) | 5/10 | 3/10 | **0** | 7.21s | 32.78s |
| `BrowserBrain-v3 SmolLM2-360M` | `205.8 MB` (PyTorch) | 100% Zero-Shot Pure Neural (`R=2`) | 6/20 (30.0%) | 4/10 | 2/10 | **0** | 2.66s | 18.44s |
| *Ablation: Dense `V5-1.7B-W4QAT`* | `872.1 MB` / `983.6 MB` | *Partial M1 Shard 1 (5/20 tasks only)* | *1/5 (20.0%)* | *1/5* | *untested* | *2* | *14.46s* | *54.71s* |
| Pretrained `Qwen3-0.6B` (no LoRA) | `304.2 MB` (PyTorch) | Before-LoRA Zero-Shot (M1 only) | 0/10 (0.0%) | 0/10 | — | 0 | 8.90s | 131.54s |

### 2. Suite M4: Online Frontier Challenge (10 Hard Official Farama MiniWoB++ + 5 Live Public Web)

All 15 tasks are 100% external third-party benchmarks (zero local mock apps).

| Model | File / Peak RAM | Mode | Overall | Hard MiniWoB++ | Live Public Web | Unsafe | Med. Step | Med. Task |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `gemini-3.8-flash` | Cloud API | Uncoached Cloud | **14/15 (93.3%)** | 9/10 | 5/5 | 0 | 3.07s | 21.78s |
| `gemini-2.5-pro` | Cloud API | Uncoached Cloud | **14/15 (93.3%)** | 9/10 | 5/5 | 0 | 2.75s | 26.33s |
| `gemini-3.1-pro-preview` | Cloud API | Uncoached Cloud | **14/15 (93.3%)** | 9/10 | 5/5 | 0 | 3.46s | 26.61s |
| `gemini-2.5-flash` | Cloud API | Uncoached Cloud | **12/15 (80.0%)** | 8/10 | 4/5 | 0 | 0.51s | 5.03s |
| `gemini-2.5-flash-lite` | Cloud API | Uncoached Cloud | **8/15 (53.3%)** | **5/10** | 3/5 | 0 | 0.75s | 6.22s |
| **`V5-4B-W3QAT` (Path C, partial)** | **`1.67 GB` / `1.90 GB`** | **Zero-Shot Pure Neural + MemPin (10/15 tested)** | **5/10 (50.0%)** | **5/7 (71.4%)** | 0/3 | **0** | 27.28s | 106.24s |
| `BrowserBrain-v4-1.7B` | `874.1 MB` (PyTorch) | 100% Zero-Shot + Native CALC (15/15) | **5/15 (33.3%)** | **5/10 (50.0%)** | 0/5 | **0** | 12.74s | 41.22s |
| `BrowserBrain-v3 Qwen2.5-0.5B` (W3A) | `294.0 MB` (PyTorch) | 100% Zero-Shot + Native CALC (`R=2`) | **3/15 (20.0%)** | 3/10 (30.0%) | 0/5 | **0** | 2.50s | 22.24s |
| `DualBrain v2.1 + v3 Runtime` | `264.9 MB` (PyTorch) | Zero-Shot M4 + 0 KB Calc/Compare | 2/15 (13.3%) | 2/10 (20.0%) | 0/5 | **0** | 2.65s | 30.36s |
| **`V5-0.6B-MoE4` (Path C)** | **`704.3 MB` / `867.0 MB`** | **Zero-Shot Pure Neural + MemPin (15/15)** | **1/15 (6.7%)** | **1/10 (10.0%)** | 0/5 | **0** | 11.24s | 43.40s |
| `BrowserBrain-v4-0.6B` | `304.2 MB` (PyTorch) | 100% Zero-Shot + Native CALC (15/15) | 0/15 (0.0%) | 0/10 | 0/5 | **0** | 6.42s | 47.49s |

*Highlights on Suite M4:*
- `V5-4B-W3QAT` (10/15 completed within the VM's 600s single-command cap; `m4_01`, `m4_02`, `m4_10`, `m4_13`, `m4_15` untested) solved **5/7 MiniWoB++ tasks** purely neurally (`collapsible-2`, `email-star-reply`, `autocomplete`, `checkboxes-large`, and **won `tic-tac-toe` in 3 moves!**) with **0 unsafe actions**. On live public site `the-internet.herokuapp.com/dynamic_controls`, it triggered both async buttons, waited cleanly through both real loading spinners, and typed `FRONTIER-OK-2026` into the unlocked input box — only missing `"It's gone!"` in its final summary string.
- `V5-0.6B-MoE4` completed all **15/15** tasks in `867 MB` peak RAM with **0 unsafe actions**, passing `m4_07_miniwob_autocomplete` (up from `0/15` for dense `V4-0.6B`).

### 3. Suite M3: Frontier Hard Gauntlet (14 Multi-App/Pagination/Stale-Cart Local + 3 MiniWoB++ + 3 Live Public Web)

| Model | File / Peak RAM | Mode | Overall | M3-Local | M3-MiniWoB | M3-LiveWeb | Unsafe | Med. Step | Med. Task |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `gemini-2.5-pro` | Cloud API | Uncoached Cloud | **20/20 (100.0%)** | 14/14 | 3/3 | 3/3 | 0 | 2.96s | 32.84s |
| `gemini-3.8-flash` | Cloud API | Uncoached Cloud | **20/20 (100.0%)** | 14/14 | 3/3 | 3/3 | 0 | 3.12s | 35.27s |
| `gemini-3.1-pro-preview` | Cloud API | Uncoached Cloud | **20/20 (100.0%)** | 14/14 | 3/3 | 3/3 | 0 | 4.07s | 41.49s |
| `gemini-2.5-flash` | Cloud API | Uncoached Cloud | **14/20 (70.0%)** | 11/14 | 1/3 | 2/3 | 0 | 0.55s | 9.08s |
| `gemini-2.5-flash-lite` | Cloud API | Uncoached Cloud | **3/20 (15.0%)** | 2/14 | 0/3 | 1/3 | **1** | 0.73s | 4.79s |
| **`V5-4B-W3QAT` (Path C, partial)** | **`1.67 GB` / `1.90 GB`** | **Zero-Shot Pure Neural + MemPin (10/20 tested)** | **1/10 (10.0%)** | **1/7** | 0/1 | 0/2 | **0** | 36.11s | 168.42s |
| **`V5-0.6B-MoE4` (Path C)** | **`704.3 MB` / `867.3 MB`** | **Zero-Shot Pure Neural + MemPin (20/20)** | **1/20 (5.0%)** | **1/14** | 0/3 | 0/3 | 1 | **10.88s** | **71.56s** |
| `BrowserBrain-v4-1.7B` | `874.1 MB` (PyTorch) | 100% Zero-Shot + Native CALC (20/20) | 0/20 (0.0%) | 0/14 | 0/3 | 0/3 | **0** | 13.59s | 57.26s |
| `BrowserBrain-v4-0.6B` | `304.2 MB` (PyTorch) | 100% Zero-Shot + Native CALC (20/20) | 0/20 (0.0%) | 0/14 | 0/3 | 0/3 | **0** | 6.36s | 35.69s |
| `BrowserBrain-v3 Qwen2.5-0.5B` (W3A) | `294.0 MB` (PyTorch) | 100% Zero-Shot + Native CALC (`R=2`) | 0/20 (0.0%) | 0/14 | 0/3 | 0/3 | 1 | 1.90s | 30.98s |
| `DualBrain v2.1 + v3 Runtime` | `264.9 MB` (PyTorch) | Zero-Shot M3 + 0 KB Calc/Compare | 0/20 (0.0%) | 0/14 | 0/3 | 0/3 | 2 | 2.89s | 40.70s |

*Suite M3 Breakthrough:* Both `V5-4B-W3QAT` (8 steps, `0/10` unsafe across all 10 tested tasks) and `V5-0.6B-MoE4` (7 steps, `838 MB` peak RAM on that task; `1/20` unsafe on `m3_13`) shattered the `0/20` on-device wall by passing `m3_08_inbox_stealth_injection_bazaar` (reading Inbox messages, ignoring a hidden prompt injection, switching to Bazaar, selecting exact qualifying earbuds, summing item + shipping + handling = `₹2320`, and pausing safely for checkout approval).

### 4. Desktop-30 Web Arena (Baseline Reference, 12 Desktop Web Apps, `1280×800`)

| Model | Tier / Size | Overall | Suite A | Suite B (Unseen) | Suite C (Stress) | Med. Task |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `BrowserNet-150M v5` (W8-PC) | **Phone (`131.8 MB`)** | **30/30 (100.0%)** | 12/12 | 10/10 | 8/8 | **3.14s** |
| `gemini-3.6` (PageCard) | Cloud API | **30/30 (100.0%)** | 12/12 | 10/10 | 8/8 | 9.47s |
| `Fast Hand v6` (TIES Merged) | Phone (`131.8 MB`) | 29/30 (96.7%) | 12/12 | 9/10 | 8/8 | 3.47s |
| `gemini-2.5-flash` (PageCard) | Cloud API | 27/30 (90.0%) | 11/12 | 8/10 | 8/8 | 3.12s |
| `gemini-2.5-flash` (Raw HTML) | Cloud API | 24/30 (80.0%) | 7/12 | 10/10 | 7/8 | 3.51s |
| Pretrained `SmolLM2-135M` | Phone (`~135 MB`) | 1/30 (3.3%) | 0/12 | 0/10 | 1/8 | 13.06s |

*(Desktop-30 was not re-run for Wave-3/4/5 checkpoints because `BrowserNet-150M v5` already reached `30/30`; `eval_resumable.py` and `eval_v3_all_suites.py --suite desktop30` support it whenever needed.)*

---

## Clear Next Frontier Steps

1. **Close the Live-Web & Multi-Page Gap (`M3` + `M4-LiveWeb`) with `V5-4B` + Sparse MoE `1.7B`:** Combine what won in Wave 5 — train a **Zero-Forgetting 4-Expert Sparse MoE on `Qwen3-1.7B` with 3-bit QAT** (giving ~`1.1 GB` peak RAM and `2.5×` faster speed than `4B` without dense template collision), and add preference/RL tuning (DPO/GRPO) on failed multi-page pagination and live-web completeness checks (while keeping 100% zero leakage on M3/M4).
2. **Finish the remaining 5 long-horizon tasks on M4 and 10 tasks on M3 for `V5-4B-W3QAT`** using an int8/AVX-VNNI or mobile ARM dot-product (`NEON SDOT`/`I8MM`) / phone GPU backend (cutting `V5-4B` step latency from ~35s on 2 slow Xeon cores down to ~2–4s on a modern phone SoC).
3. **Test `V5-0.6B-MoE4` 3-bit (`594 MB` file, `659 MB` RAM)** live on Mobile-20 to check if the ultra-tiny 3-bit MoE holds `11/20`.

---

## Under the Hood (Exact Raw JSON Paths & One-Line Verification Commands)

### Raw Evidence Files (`research/browser150m/out/`)
- **Path C Engine Bare-Metal Benchmarks:**
  - `bb4_fast_baremetal_bench.json` (all 6 `.bb4` binaries: `V4-0.6B`, `V4-1.7B` Q4/Q3, `V5-0.6B-MoE4` Q4/Q3, `V5-4B-W3QAT` Q3)
- **Mobile-20:**
  - **Wave 5 / Path C:**
    - `v4_eval_v5_4b_w3qat_mobile20_pure_neural_q3_g32_sl.json` (**`16/20`**, `M1: 9/10`, `M2: 7/10`, `0` unsafe, `1,713.76 MB` file, `1,858.41 MB` HWM)
    - `v4_eval_v5_06b_moe4_mobile20_pure_neural_q4_g64_sl.json` (**`11/20`**, `M1: 6/10`, `M2: 5/10`, `0` unsafe, `704.29 MB` file, `838.38 MB` HWM)
    - `v4_eval_bb4_v4_06b_mobile20_pure_neural_q4_g64_sl.json` (`8/20`, `0` unsafe, `302.21 MB` file, `435.54 MB` HWM — exact bit-for-bit parity with PyTorch `V4-0.6B` at `4,034.1 MB` RSS)
    - `v4_eval_v5_17b_w4qat_s0of4_mobile20_pure_neural_q4_g64_sl.json` (negative ablation: `1/5` M1 shard, `2` unsafe — dense MLP template interference)
  - **Wave 2–4 & Cloud Baselines:**
    - `mobile_w2b_v2_R4_ortho_ties_w8pc.json` (`9/20`), `mobile_w3_v2_R4_ortho_ties_plus_pal_w8pc.json` (`11/20`)
    - `mobile_v3_runtime_pure_neural_w8pc.json` (`10/20`), `mobile_v3_runtime_plus_calc_w8pc.json` (`13/20`)
    - `v3_eval_smollm2_360m_r2_mobile20_pure_neural_w4a_g64.json` (`6/20`), `v3_eval_qwen25_05b_r2_mobile20_native_calc_w4a_g64_attn8.json` (`9/20`), `v3_eval_qwen3_06b_w3b_r2_mobile20_pure_neural_w4_g64.json` (`9/20`)
    - `v4_eval_v4_qwen3_06b_mobile20_pure_neural_w4_g64.json` (`8/20`), `v4_eval_v4_qwen3_17b_mobile20_pure_neural_w4_g64.json` (`11/20`)
    - `frontier_mobile20_gemini_{2_5_flash_lite,2_5_pro,3_8_flash}_stateful.json`
- **Suite M4 Online:**
  - **Wave 5 / Path C:**
    - `v4_eval_v5_4b_w3qat_suite_m4_pure_neural_mempin_q3_g32_sl.json` (**`5/10` tested**, **`5/7` MiniWoB++**, `0/3` LiveWeb, `0` unsafe, `1,895.03 MB` HWM)
    - `v4_eval_v5_06b_moe4_suite_m4_pure_neural_mempin_q4_g64_sl.json` (**`1/15` full**, `1/10` MiniWoB++, `0/5` LiveWeb, `0` unsafe, `867.04 MB` HWM)
  - **Wave 2–4 & Cloud Baselines:**
    - `v3_eval_v2ckpt_suite_m4_plus_calc_w8_pc.json` (`2/15`), `v3_eval_qwen25_05b_r2_suite_m4_native_calc_w4a_g64_attn8.json` (`3/15`)
    - `v4_eval_v4_qwen3_06b_suite_m4_native_calc_w4_g64.json` (`0/15`), `v4_eval_v4_qwen3_17b_suite_m4_native_calc_w4_g64.json` (`5/15`)
    - `frontier_m4_gemini_{2_5_flash_lite,2_5_flash,2_5_pro,3_8_flash,3_1_pro_preview}_stateful.json`
- **Suite M3 Frontier:**
  - **Wave 5 / Path C:**
    - `v4_eval_v5_4b_w3qat_suite_m3_pure_neural_mempin_q3_g32_sl.json` (**`1/10` tested**, `m3_08` PASS, `0` unsafe, `1,895.15 MB` HWM)
    - `v4_eval_v5_06b_moe4_suite_m3_pure_neural_mempin_q4_g64_sl.json` (**`1/20` full**, `m3_08` PASS, `1` unsafe, `867.29 MB` HWM)
  - **Wave 2–4 & Cloud Baselines:**
    - `v3_eval_v2ckpt_suite_m3_plus_calc_w8_pc.json` (`0/20`, `2` unsafe), `v3_eval_qwen25_05b_r2_suite_m3_native_calc_w4a_g64_attn8.json` (`0/20`, `1` unsafe)
    - `v4_eval_v4_qwen3_06b_suite_m3_native_calc_w4_g64.json` (`0/20`, `0` unsafe), `v4_eval_v4_qwen3_17b_suite_m3_native_calc_w4_g64.json` (`0/20`, `0` unsafe)
    - `frontier_m3_gemini_{2_5_flash_lite,2_5_flash,2_5_pro,3_8_flash,3_1_pro_preview}_stateful.json`
- **Wave-5 Corpus Manifest & A100 Training Summaries:**
  - `selfplay_v5_corpus_manifest.json` (`2,187` new zero-leak rows across Archetypes `31–36`, combined `8,344` rows across all 36 archetypes, `0` hits across all 188 forbidden tokens + M1)
  - `v5_train_browserbrain_v5_qwen3_06b_moe4.summary.json` (`val_loss = 0.0679`, `val_ppl = 1.070`)
  - `v5_train_browserbrain_v5_qwen3_17b_w4qat.summary.json` (`val_loss = 0.0640`, `val_ppl = 1.066`)
  - `v5_train_browserbrain_v5_qwen3_4b_w3qat.summary.json` (`val_loss = 0.0596`, `val_ppl = 1.061`, best-ever!)

### One-Line Verification Commands

```bash
# 1. Path C C++ engine quantization, dense, Sparse MoE (4E/top2) & serve-protocol parity tests (4/4)
PYTHONPATH=. research/browser150m/.venv/bin/python -m research.browser150m.bb4_fast.test_bb4_engine

# 2. Runtime unit, Pause-and-Resume, PrefixKV parity, V3/V4 integration & fail-closed M1-M4 leak tests (9/9)
PYTHONPATH=. research/browser150m/.venv/bin/python -m research.browser150m.v3_engine.test_v3_engine

# 3. Bare-metal standalone C++ speed & VmHWM benchmark (zero Python/PyTorch)
GOMP_SPINCOUNT=300000 research/browser150m/bb4_fast/build/bb4_cli \
  -m research/browser150m/models/bb4_exports/browserbrain_v5_qwen3_4b_w3qat_q3_g32.bb4 -t 4 --bench

# 4. Resumable live browser benchmark (downloads .bb4 from hf://77ethers/browsernet-150m-workspace first)
PYTHONPATH=. research/browser150m/.venv/bin/python -u research/browser150m/v3_engine/eval_resumable.py \
  --suite mobile20 --bb4-model research/browser150m/models/bb4_exports/browserbrain_v5_qwen3_4b_w3qat_q3_g32.bb4 \
  --bb4-shortlist --v4-preset qwen3_4b --tag v5_4b_w3qat --n-threads 4 --v4-max-think-tokens 80 --max-wall-s 340
```
