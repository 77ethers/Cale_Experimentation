# BrowserNet-150M: Persistent Master Plan & Nut-by-Nut Engineering Log

> **Goal:** Build the smallest possible **~150M-parameter browser-use model** (~85–95 MB at 4-bit) that runs blazingly fast on a **4-core CPU** and systematically tighten every single nut and bolt until it startles and beats much larger elite models on real browser tasks.
> **Strict Isolation:** Lives cleanly inside `research/browser150m/` — Milestone-1 Neuron-Tree files in `research/clean/` stay 100% untouched.

---

## 1. Plain-English Strategy (The 8 Nuts & Bolts)

Every nut removes a giant waste that normally forces browser models to be 50× larger:

| Nut # | Component | Why It Matters | Target Payoff | Status |
|---|---|---|---|---|
| **Nut 1** | **2T-Token Warm-Start + Zero-Truncation Browser Anchors** | Keeps 2T-token English/code/numeric intelligence (`134.5M` backbone + `1.9M` browser heads = **`136.4M` params**, `73.2 MB` Q4) with exact token anchors (`[EL]`, per-fact `[CTX]`, `[DEC]`) and zero control truncation across all 30 tasks. | Full world knowledge + exact structural grounding inside `136.4M` params. | **Built & Verified** (Rung 2) |
| **Nut 2** | **Adaptive Condensed-Token Bidirectional Looped Core (30→48→66L)** | Pass 1 runs 30 causal layers once; Loops 2–3 loop 18 shared middle layers **bidirectionally** over ONLY the ~25–50 condensed semantic anchors (Goal/Alerts/Facts + live `[EL]` + `[DEC]`) with learned halting gate. | **+18 layers for just `+59 ms`** on 4 CPU cores (`252 → 311 → 368 ms`). | **Built & Training** (v1 on L4) |
| **Nut 3** | **Zero-Cost Browser Page Card Compiler (3a/3b/3c)** | Real `elementFromPoint` hit-testing + 2D screen grid tags + step diffs (`+NEW`, `~CHG`, `!NO_CHANGE`) + injection shield + **3b** `:: ParentContext` disambiguation + **3c** leaf-first structured text extraction. | **5.2×–15.0× smaller input** in **~8–11 ms**; lifted Gemini 2.5 Flash `80%→90%` and 3.6 Flash to **`100% (30/30)`**. | **Built & Proven** (Rung 1) |
| **Nut 4** | **Direct Action + Element Pointer + Progress Critic Heads + Static-KV Micro-Writer** | Picks action + points directly to live `#0..#M` element in **0 generated tokens** for ~80% of steps; wakes pre-allocated static-KV (`enable_gqa=True`) micro-writer only for `type`/`select`/`done`. | **5.4× faster** than stock SmolLM2-135M JSON grammar (`252 ms` vs `1,349 ms` on 4 CPU cores). | **Built & Verified** (Rung 2) |
| **Nut 5** | **External 5-Line Task Ledger + Loop Killer** | Keeps Goal locked at top, compact action outcomes, automatic `[NO_OP_BLOCKED]` dead-button masking, and Cale `constrain.py` dynamic schema. | Verified 100% decoy recovery on `/chaos/decoy` & zero goal drift. | **Built & Proven** (Rung 1) |
| **Nut 6** | **Speed-as-Intelligence: Critic Boost, Repeat-State Loop Breaker & Self-Compiling Skill Cache** | Automatically escalates to 66L on `!NO_CHANGE`/errors/revisits, blocks exact repeat loops, and compiles verified traces into `<15 ms` semantic recipes with instant 150M fallback (always scored strictly separately from cold zero-shot!). | Higher multi-step reliability cold + `<15 ms` warm replay on recurring sites. | **Built** (Eval next) |
| **Nut 7** | **Procedural Synth Gym + 10-Archetype Live-Chrome Gym + Hard-Negative Margin + Closed-Loop DAgger** | 24k+ procedural web tasks + 400-episode real-Chrome synthetic gym (verified **0 Suite B/C contamination**) + hard-negative pointer margin loss + live-Chrome on-policy DAgger (`v3`). | Eliminates sim-to-real gap and covariate shift without ever touching Suite B/C. | **Built** (v1 training; v2/v3 ready) |
| **Nut 8** | **4-Core CPU Engine (PyTorch INT8 + Static KV + ONNX 4-Bit `MatMulNBits`)** | Measured static-KV `1.37×` decode speedup (`426 → 311 ms`); benchmarking fused AVX-512 4-bit `MatMulNBits` ONNX Runtime next to push toward ~100–150 ms/step in ~75 MB. | Sub-200 MB RAM + blazing 4-core CPU latency beating cloud APIs. | **In Progress** (8b done, 8c next) |

---

## 2. Anti-Circularity & Honest Benchmark Rules

We follow the repo's strict scientific standards so we never manufacture false confidence:
1. **Zero LLM-judge grading:** Every task in our Arena has a **100% deterministic programmatic verifier** inspecting real browser state, DOM values, server state, or exact extracted facts.
2. **Break the dataset trap (3 strictly separate suites):**
   - **Suite A — Core Workflows (Training / Iteration Split):** E-commerce store, flight search/booking, SaaS CRM/ticket board.
   - **Suite B — Never-Seen Held-Out Sites (ZERO training exposure!):** Completely different HTML patterns, custom `div` clickables, unlabeled SVG icon buttons, multi-panel settings, dynamic tables, and multi-page comparison tasks.
   - **Suite C — Chaos, Recovery & Security Stress Suite (ZERO training exposure!):** Surprise cookie/promo walls, decoy no-op buttons, strict form validation requiring fix-and-retry, dead-end flows requiring backtracking, and hidden-text prompt injections trying to hijack the agent.
3. **Always report 3 numbers side-by-side:**
   - **Task Success Rate (%)** split across Suite A, Never-Seen Suite B, and Chaos Suite C
   - **Real 4-Core CPU Latency (`ms/step` & `s/task`)** measured directly on this 4-core CPU
   - **Peak RAM (MB)** alongside Chrome
4. **Honest physics boundary:** We test head-to-head against both standard small local models AND a real frontier cloud model (Gemini) on the exact same Arena, reporting wins and misses plainly.

---

## 3. Rung-by-Rung Execution Roadmap

- **Rung 0 (Baseline):** Stock raw-HTML & naive small-model vs. frontier cloud model baselines on all 3 suites.
- **Rung 1 (Nuts 3 + 5 — Zero Training):** Page Card Compiler + Diffs + Task Ledger + Injection Shield + Cale constrained output (`cale/constrain.py`). Measure real compression ratio, <15 ms CPU compiler time, and accuracy jump with zero model changes!
- **Rung 2 (Nuts 1 + 2 + 4 + 8 — Custom 150M Model & CPU Timing):** Build `BrowserNet-150M` (tight browser vocab + hybrid reader + looped reasoning core + direct Action/Pointer/Critic/Writer heads), verify exact parameter count (~150M), export quantized CPU path, and measure **real 4-core CPU ms/step** at 1, 2, 4, and 8 loops.
- **Rung 3 (Nut 7 Part 1 — Teacher Distillation + Chaos Recovery on HF Jobs GPU):** Generate diverse synthetic procedural web apps + frontier teacher soft-ranking trajectories (strictly excluding Suite B & C!), train `BrowserNet-150M` on remote GPU, evaluate locally on 4-core CPU.
- **Rung 4 (Nuts 2 + 6 + 7 Part 2 — Adaptive Looping + Critic Backtracking + Live Browser RL):** Enable confidence-triggered deeper loops + instant #2 fallback/backtracking + parallel browser RL.
- **Rung 5 (Nut 6 + 8 + Neuron-Tree Showdown):** Add micro-vision unlabeled-icon fallback + self-compiling skill cache + head-to-head test against Neuron-Tree selective carving once Milestone 2 reaches language models.
