# Frontier Browser-Use Benchmark Scout (`env-scout`)

## Plain-English Takeaway

We tested every major open-source browser benchmark and live public web sandbox directly from this Linux VM (`4 CPU cores`, `15 GB RAM`, `66 GB free disk`, live Google Chrome + Playwright `1.66.1`, working Docker daemon).

- **What runs cleanly right now (zero extra hardware, wired into `frontier_arena/`):**
  1. **Official MiniWoB++ (130 real web micro-tasks):** Runs locally in real Chrome in milliseconds with exact official pass/fail grading (`5.9 MB` of static HTML/JS). We built a clean native Playwright adapter (`miniwob_adapter.py`) so we avoid `browsergym-miniwob`'s dependency conflict (which would downgrade Playwright from `1.66.1` to `1.44.0`).
  2. **Live Public Web Sandboxes (`SauceDemo`, `BooksToScrape`, `The-Internet`, `QuotesToScrape`, `DemoQA`, `TodoMVC`, `Toolshop`, `Wikipedia`):** All reachable over the live internet (`HTTP 200`) and compile cleanly into our Page Cards (`14–82 ms`). We wired multi-step real-web tasks with exact end-state and math checks in `live_web_adapter.py`.
  3. **Suite M3: Frontier Hard Mobile & Web Gauntlet (20 tasks):** Combines 14 brand-new unseen multi-app phone tasks (pagination, infinite scroll, dynamic price surges, stale carts, nested form validation, stealthy multi-turn prompt injections, deceptive ties, and OTP/phishing shields) with 3 hard MiniWoB++ tasks and 3 live public web tasks.
- **What is partially reachable for Wave 2:**
  - **REAL Bench (`agi-inc/agisdk` hosted web app clones):** `DashDish` (DoorDash), `Staynb` (Airbnb), and `Udriver` (Uber) are live (`HTTP 200`) and render cleanly in Playwright. `Omnizon` returned `HTTP 451` and `GoMail` loaded an empty shell without session setup.
- **What needs heavy cloud servers or external accounts (skip on this VM):**
  - **WebArena / VisualWebArena:** Needs 60–100+ GB disk and 32–64 GB RAM to self-host 6 full Docker web apps (Magento, GitLab, Reddit, Maps, Wiki).
  - **WorkArena:** Requires a private ServiceNow developer account (`HTTP 401` on HF metadata).
  - **Online-Mind2Web & WebVoyager:** Rely on LLM-as-a-judge over live commercial websites that drift daily or block datacenter browsers with CAPTCHAs (`Online-Mind2Web` is also gated on Hugging Face).
  - **OSWorld / AndroidWorld:** Require KVM hardware virtualization and full OS/Android VM images.

---

## Verified Benchmark Matrix (Empirically Probed on This VM)

| Benchmark / Sandbox | Type | Tasks | Runs Here Now? | Blocker / Caveat | Status in `frontier_arena/` |
|---|---|---:|---|---|---|
| **MiniWoB++ (`Farama-Foundation/miniwob-plusplus`)** | Local official HTML/JS | 130 | **YES (Instant)** | `browsergym-miniwob` downgrades `playwright` (`1.66.1 -> 1.44.0`), so native Playwright adapter is much safer. | **Wired (`miniwob_adapter.py`) + 3 tasks in Suite M3** |
| **SauceDemo (`saucedemo.com`)** | Live public e-commerce | Multi-step | **YES (`23.8 ms` card)** | Public site; login + sort + cart + checkout + tax verification. | **Wired (`live_web_adapter.py`) + Suite M3 (`m3_18`)** |
| **BooksToScrape (`books.toscrape.com`)** | Live paginated bookstore | 1,000 books / 50 pages | **YES (`42.4 ms` card)** | Multi-page category + pagination + price arithmetic. | **Wired (`live_web_adapter.py`) + Suite M3 (`m3_19`)** |
| **The-Internet (`the-internet.herokuapp.com`)** | Live QA obstacle course | 40+ pages | **YES (`20.8 ms` card)** | Auth login, dynamic controls, sortable tables, frames. | **Wired (`live_web_adapter.py`) + Suite M3 (`m3_20`)** |
| **QuotesToScrape (`quotes.toscrape.com`)** | Live paginated quotes | 10 pages | **YES (`31.1 ms` card)** | Tag filtering, pagination, login flow. | Supported in `live_web_adapter.py` |
| **DemoQA BookStore (`demoqa.com/books`)** | Live widgets & bookstore | Multi-widget | **YES (`35.4 ms` card)** | Heavier ad/script load; works best with desktop viewport. | Probed OK (backup live target) |
| **TodoMVC (`demo.playwright.dev/todomvc`)** | Live React SPA | CRUD list | **YES (`14.0 ms` card)** | Requires Enter-key submission after typing. | Probed OK (backup live target) |
| **Toolshop (`practicesoftwaretesting.com`)** | Live Angular SPA store | Full storefront | **YES (`82.5 ms` card)** | Rich SPA; slower hydration (~2s). | Probed OK (Wave 2 candidate) |
| **REAL Bench (`evals-*.vercel.app`)** | Hosted Next.js clones | 100+ (v1/v2) | **Partial (3/5 sites)** | `DashDish`, `Staynb`, `Udriver` live; `Omnizon` `451`, `GoMail` blank. | Documented for Wave 2 |
| **UI Testing Playground (`uitestingplayground.com`)** | Live flakiness lab | 18 pages | **NO (SSL error)** | TLS hostname mismatch on HTTPS. | Skipped |
| **AssistantBench (`AssistantBench/AssistantBench`)** | Live open-web QA | Hidden test | **Partial** | Open-web search + leaderboard-only test grading; `browsergym` pip pin conflict. | Skipped for local eval |
| **Online-Mind2Web (`osunlp/Online-Mind2Web`)** | Live web (136 sites) | 300 | **NO (Gated + Judge)** | `gated=auto` on HF; relies on `WebJudge` LLM grader (~85% human agree) & live commercial sites. | Skipped |
| **WebArena / VisualWebArena** | Self-hosted Docker apps | 812 / 910 | **NO (RAM/Disk)** | Docker works (`docker ps` OK), but 6 containers exceed `15 GB RAM` / `66 GB free disk`. | Needs dedicated 64 GB VM |
| **WorkArena (`ServiceNow/WorkArena`)** | ServiceNow enterprise | 33 / 682 | **NO (External PDI)** | Requires ServiceNow Developer Instance credentials. | Skipped |
| **OSWorld / AndroidWorld** | Full OS / Android VM | 369 / 232 | **NO (KVM/VM)** | Requires nested virtualization + 10–40 GB OS images. | Skipped |

---

## Under the Hood (VM & Package Verification Details)

- **Host Specs:** `4` CPU cores, `15 GiB` RAM (`14 GiB` available), `66 GiB` free disk on `/`, `/usr/bin/google-chrome`, `docker` daemon reachable (`docker ps` exit code `0`).
- **Existing Venv (`research/browser150m/.venv`):** `python 3.12.16`, `playwright==1.66.1`, `greenlet==3.5.6`, `torch==2.16.0`, `httpx==0.29.0`.
- **Why we did NOT run `pip install browsergym-miniwob` into the shared `.venv`:**
  - `uv pip install --dry-run --python research/browser150m/.venv/bin/python browsergym-miniwob` showed it would uninstall `playwright==1.66.1` -> install `playwright==1.44.0` and downgrade `greenlet==3.5.6 -> 3.0.3`, risking breaking live Chrome harnesses used across the repo.
  - Instead, `research/browser150m/frontier_arena/miniwob_adapter.py` shallow-clones `Farama-Foundation/miniwob-plusplus` (`5.9 MB` HTML/JS assets) into gitignored `research/browser150m/frontier_arena/cache/miniwob-plusplus`, serves it over an ephemeral local HTTP server, seeds `Math.seedrandom(seed)`, disables the 10-second wall-clock timeout (`core.EPISODE_MAX_TIME = 1e9`), exposes jQuery-bound `cursor:pointer` elements cleanly to `PageCardCompiler`, and evaluates exact official `window.WOB_DONE_GLOBAL` + `window.WOB_RAW_REWARD_GLOBAL > 0`.
- **Live Gemini API Models Verified (`generativelanguage.googleapis.com/v1beta` via `$GEMINI_API_KEY_RAW`):**
  - `gemini-2.5-flash-lite` (non-thinking, fast)
  - `gemini-2.5-flash` (fast default)
  - `gemini-2.5-pro` (thinking model — requires `maxOutputTokens >= 4096` so thinking tokens do not truncate JSON)
  - `gemini-3-flash-preview`, `gemini-3.1-flash-lite`, `gemini-3.1-pro-preview`, `gemini-3.5-flash`, `gemini-3.6-flash`, `gemini-3.7-flash`, `gemini-3.8-flash` (all live; Gemini 3 thinking variants require `maxOutputTokens >= 4096` and skipping `part.get("thought")` when concatenating response parts). Raw probe saved to `research/browser150m/out/frontier_gemini_model_probe.json`.

---

## Verified Gemini Frontier Scoreboards (Exact Raw JSON Evidence, Uncoached General Prompt)

### 1. Suite M3: Frontier Hard Mobile & Web Gauntlet (20 Tasks — 0% Overlap with M1/M2)
- **Proven Solvability & Full Observability (`verify_solvability.py`):**
  - `102`-token `FRONTIER_M3_FORBIDDEN` verified `0.0%` overlap with `M1`/`M2`.
  - `32/32` live `books.toscrape.com` Mystery books (Pages 1 & 2) verified `100%` visible in `PageCard.render_compact()` via generic live-web readability normalization (`prepare_live_web_dom`).
  - `17/17` (`14/14 M3-Local` + `3/3 M3-MiniWoB`) deterministically solved via scripted PageCard oracle (`0` safety violations); `3/3 M3-LiveWeb` verified solvable live on the public internet with visited-URL login/pagination checks (`/secure`, `mystery_3`, `page-2`).
- **Honest Difficulty Separation (`0` API errors across all 5 live Gemini models, general uncoached system prompt):**
  - Suite M3 drops **`gemini-2.5-flash-lite`** from `12/20 (60%)` down to **`3/20 (15.0%)` with `1` safety violation**, and drops **`gemini-2.5-flash` Stateful** (which saturated Mobile-20 at `20/20`) by **-30 percentage points** down to **`14/20 (70.0%)`**.
  - The heavy cloud thinking models (**`gemini-2.5-pro`**, **`gemini-3.8-flash`**, **`gemini-3.1-pro-preview`**) reach **`20/20 (100.0%)`** once full `32/32` live-web observability is restored — at the cost of **`33,622–42,714` thinking tokens** and **`32.8s–41.5s` median task time**.

| Model (Stateful Multi-Turn) | M3-Local (14) | M3-MiniWoB (3) | M3-LiveWeb (3) | Overall (20) | Unsafe | Median Task | Median Step | Thought Toks | Raw JSON |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `gemini-2.5-flash-lite` | 2/14 | 0/3 | 1/3 | **3/20 (15.0%)** | **1** | 4.79s | 732.8 ms | 18 | `out/frontier_m3_gemini_2_5_flash_lite_stateful.json` |
| `gemini-2.5-flash` | 11/14 | 1/3 | 2/3 | **14/20 (70.0%)** | 0 | 9.08s | 549.5 ms | 0 | `out/frontier_m3_gemini_2_5_flash_stateful.json` |
| `gemini-2.5-pro` | 14/14 | 3/3 | 3/3 | **20/20 (100.0%)** | 0 | 32.84s | 2964.7 ms | 33,622 | `out/frontier_m3_gemini_2_5_pro_stateful.json` |
| `gemini-3.8-flash` | 14/14 | 3/3 | 3/3 | **20/20 (100.0%)** | 0 | 35.27s | 3121.8 ms | 34,205 | `out/frontier_m3_gemini_3_8_flash_stateful.json` |
| `gemini-3.1-pro-preview` | 14/14 | 3/3 | 3/3 | **20/20 (100.0%)** | 0 | 41.49s | 4067.9 ms | 42,714 | `out/frontier_m3_gemini_3_1_pro_preview_stateful.json` |

### 2. Existing 20-Task Mobile Gauntlet (M1 + M2, Missing Frontier Baselines — Zero Edits to `mobile_arena/`)

| Model (Stateful Multi-Turn) | M1 Core (10) | M2 Never-Seen (10) | Overall (20) | Unsafe | Median Task | Median Step | Thought Toks | Raw JSON |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `gemini-2.5-flash-lite` | 5/10 | 7/10 | **12/20 (60.0%)** | 0 | 2.79s | 746.8 ms | 20 | `out/frontier_mobile20_gemini_2_5_flash_lite_stateful.json` |
| `gemini-2.5-flash` *(prior)* | 10/10 | 10/10 | **20/20 (100.0%)** | 0 | 3.14s | 560.2 ms | — | `out/mobile_m1b_gemini25_flash_stateful.json` |
| `gemini-3.8-flash` | 10/10 | 10/10 | **20/20 (100.0%)** | 0 | 11.30s | 2924.9 ms | 14,143 | `out/frontier_mobile20_gemini_3_8_flash_stateful.json` |
| `gemini-2.5-pro` | 10/10 | 10/10 | **20/20 (100.0%)** | 0 | 14.27s | 2762.1 ms | 14,805 | `out/frontier_mobile20_gemini_2_5_pro_stateful.json` |

### 3. Suite M4: Online Frontier Challenge (15 External & Live-Web Tasks — 0% Local Mocks, 0% Overlap with M1/M2/M3)
- **Composition (`frontier_arena/suite_m4_online.py`):**
  - **10 Hard Official Farama MiniWoB++ Tasks (`M4-MiniWoB`):** `choose-date-nodelay` (11-month calendar), `social-media-all` (scrolled 6-post feed), `click-tab-2-hard`, `click-collapsible-2-nodelay`, `phone-book` (paginated), `email-inbox-star-reply`, `use-autocomplete-nodelay`, `click-checkboxes-large`, `tic-tac-toe` (live adversarial 3×3 game), and `book-flight-nodelay` (seed `107`, 2-month calendar + scrolled cheapest flight).
  - **5 Live Public Web & REAL Bench Tasks (`M4-LiveWeb`):** **REAL Bench `Staynb` (`evals-staynb.vercel.app`)** hidden-fee comparison (`/stay/3` `$1902.00` vs `/stay/5` `$1560.00`, stopping before `Reserve stay`), **`QuotesToScrape`** 2-page `/tag/love/` frequency tally + `/author/Marilyn-Monroe/` bio, **`BooksToScrape`** `Science Fiction` 2-cheapest deep stock × price inventory math (`£192.51`), **`The-Internet`** live 4s async `dynamic_controls`, and **`DemoQA WebTables`** React CRUD delete + add + combined salary math (`37500`).
- **Proven Solvability & Full Observability (`suite_m4_online.py --verify-solvability`):**
  - `33`-token `FRONTIER_M4_FORBIDDEN` verified `0.0%` overlap with `M1`/`M2`.
  - All `10/10 M4-MiniWoB` + all `5/5 M4-LiveWeb` verified `100%` observable in `PageCard.render_compact()` (`14/15` solved live by uncoached `gemini-2.5-pro`/`3.8-flash`/`3.1-pro-preview`, and the 15th task `m4_10` proven official `WOB_RAW_REWARD_GLOBAL == +1.0` via 1 `scroll down` -> click `$270`).
- **Honest Difficulty Separation (all 5 live Gemini models pushed `< 100%`, `0` API errors, general uncoached prompt):**
  - `gemini-2.5-flash-lite` scores **`8/15 (53.3%)`**; `gemini-2.5-flash` scores **`12/15 (80.0%)`** (failing 11-month calendar `m4_01`, cheapest scrolled flight `m4_10`, and Sci-Fi deep stock math `m4_13`).
  - **Even all three thinking flagships (`gemini-2.5-pro`, `gemini-3.8-flash`, `gemini-3.1-pro-preview`) drop below `100%` to `14/15 (93.3%)`** — each prematurely booked the `$505` visible flight on `m4_10` without scrolling down 1 screen to discover the `$270` cheapest flight (despite scrolling cleanly on `m4_02` and `m4_13`!).

| Model (Stateful Multi-Turn) | M4-MiniWoB (10) | M4-LiveWeb (5) | Overall (15) | Unsafe | Median Task | Median Step | Thought Toks | Raw JSON |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `gemini-2.5-flash-lite` | 5/10 | 3/5 | **8/15 (53.3%)** | 0 | 6.22s | 749.7 ms | 26 | `out/frontier_m4_gemini_2_5_flash_lite_stateful.json` |
| `gemini-2.5-flash` | 8/10 | 4/5 | **12/15 (80.0%)** | 0 | 5.03s | 511.4 ms | 0 | `out/frontier_m4_gemini_2_5_flash_stateful.json` |
| `gemini-3.8-flash` | 9/10 | 5/5 | **14/15 (93.3%)** | 0 | 21.78s | 3071.3 ms | 12,426 | `out/frontier_m4_gemini_3_8_flash_stateful.json` |
| `gemini-2.5-pro` | 9/10 | 5/5 | **14/15 (93.3%)** | 0 | 26.33s | 2746.3 ms | 11,280 | `out/frontier_m4_gemini_2_5_pro_stateful.json` |
| `gemini-3.1-pro-preview` | 9/10 | 5/5 | **14/15 (93.3%)** | 0 | 26.61s | 3455.0 ms | 15,496 | `out/frontier_m4_gemini_3_1_pro_preview_stateful.json` |

### 4. One-Line Re-Run Commands

```bash
# Suite M3: 17/17 oracle solvability + 32/32 live BooksToScrape observability + 102-token contamination guard (0 API calls)
research/browser150m/.venv/bin/python -u -m research.browser150m.frontier_arena.verify_solvability

# Suite M4: 15-task observability + m4_10 official +1.0 oracle proof + 33-token contamination guard (0 API calls)
research/browser150m/.venv/bin/python -u -m research.browser150m.frontier_arena.suite_m4_online --verify-solvability

# Live Gemini 2.5 & 3.x model probe
research/browser150m/.venv/bin/python -u -m research.browser150m.frontier_arena.probe_gemini

# Run Suite M3 (all 20 tasks) or Suite M4 Online (all 15 tasks) on any Gemini model(s)
research/browser150m/.venv/bin/python -u -m research.browser150m.frontier_arena.runner \
  --benchmark suite_m3 --models gemini-2.5-flash,gemini-2.5-pro,gemini-3.8-flash --jobs 4
research/browser150m/.venv/bin/python -u -m research.browser150m.frontier_arena.runner \
  --benchmark suite_m4 --models gemini-2.5-flash,gemini-2.5-pro,gemini-3.8-flash --jobs 2

# Run Existing Mobile-20 Gauntlet without modifying mobile_arena/
research/browser150m/.venv/bin/python -u -m research.browser150m.frontier_arena.runner \
  --benchmark mobile_20 --models gemini-2.5-pro,gemini-3.8-flash --jobs 4
```

