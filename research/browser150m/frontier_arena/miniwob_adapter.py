"""Native Playwright Adapter for Official Farama MiniWoB++ Benchmark (130 Tasks).

Why native instead of `pip install browsergym-miniwob`:
- `browsergym-miniwob` pins `playwright==1.44.0` and `greenlet==3.0.3`, which downgrades and
  conflicts with this repo's `playwright==1.66.1` + `greenlet==3.5.6`.
- MiniWoB++ is pure static HTML/CSS/JS (`5.9 MB`). This adapter shallow-clones the official
  `Farama-Foundation/miniwob-plusplus` repository into the gitignored local cache
  (`frontier_arena/cache/miniwob-plusplus`), serves it over an ephemeral HTTP server,
  seeds `Math.seedrandom`, disables the 10s wall-clock timer (`core.EPISODE_MAX_TIME = 1e9`),
  exposes jQuery-bound `cursor:pointer` controls cleanly for `PageCardCompiler`, and grades
  every episode using the official `window.WOB_DONE_GLOBAL` + `window.WOB_RAW_REWARD_GLOBAL > 0`.
"""
from __future__ import annotations

import functools
import http.server
import subprocess
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

CACHE_DIR = Path(__file__).resolve().parent / "cache" / "miniwob-plusplus"
MINIWOB_REPO_URL = "https://github.com/Farama-Foundation/miniwob-plusplus.git"

# Expose jQuery-bound clickable elements inside #area so standard PageCardCompiler sees them.
# Does NOT alter any task text, layout, or official MiniWoB++ reward logic.
MINIWOB_A11Y_SHIM_JS = r"""
() => {
  const area = document.getElementById('area');
  if (!area) return;
  // Clear prior shim tags to stay fresh after DOM transitions
  area.querySelectorAll('[data-mw-shim="1"]').forEach(el => {
    el.removeAttribute('role');
    el.removeAttribute('tabindex');
    el.removeAttribute('data-mw-shim');
  });

  // 0) Generic label association for MiniWoB++ inputs missing `for=` or `aria-label` (e.g. read-table-2, multi-orderings)
  for (const inp of area.querySelectorAll('input, textarea, select')) {
    if (inp.getAttribute('aria-label') || inp.getAttribute('placeholder')) continue;
    let lblTxt = '';
    const prev = inp.previousElementSibling;
    if (prev && prev.tagName === 'LABEL') {
      lblTxt = (prev.innerText || prev.textContent || '').replace(/\s+/g, ' ').trim();
    }
    if (!lblTxt) {
      const tr = inp.closest('tr');
      if (tr) {
        const th = tr.querySelector('th, td:first-child');
        if (th && !th.contains(inp)) {
          lblTxt = (th.innerText || th.textContent || '').replace(/\s+/g, ' ').trim();
        }
      }
    }
    if (lblTxt) {
      inp.setAttribute('aria-label', lblTxt.slice(0, 60));
    }
  }

  // 1) Tic-Tac-Toe / grid cells (span[id^="ttt-"])
  for (const cell of area.querySelectorAll('span[id^="ttt-"]')) {
    const idx = parseInt(cell.getAttribute('data-index') || cell.id.replace('ttt-', ''), 10);
    const r = Number.isNaN(idx) ? 0 : Math.floor(idx / 3);
    const c = Number.isNaN(idx) ? 0 : (idx % 3);
    const cls = (cell.className || '').toString();
    const mark = /mark-x|\bx\b/i.test(cls) || (cell.innerText || '').trim().toUpperCase() === 'X'
      ? 'X'
      : (/mark-o|\bo\b/i.test(cls) || (cell.innerText || '').trim().toUpperCase() === 'O' ? 'O' : 'empty');
    cell.setAttribute('role', 'button');
    cell.setAttribute('tabindex', '0');
    cell.setAttribute('aria-label', 'cell r' + r + 'c' + c + ' (' + mark + ')');
    cell.setAttribute('data-mw-shim', '1');
  }

  // Explicit interactive containers in MiniWoB++ (email threads, buttons, pagination, tree nodes, flights)
  const explicitSels = [
    '.email-thread', '.email-reply', '.email-forward', '.email-star', '.email-delete',
    '#send-forward', '#send-reply', '#close-forward', '#close-reply', '#close-email',
    '#open-search', '#search-cancel', '.email-actions .star', '.email-actions .trash',
    '.send-btn', '.close-btn', '.page-link', '.search-result a', '.flight-row',
    '.ui-datepicker-calendar a', '.ui-datepicker-prev', '.ui-datepicker-next',
    '.ui-selectmenu-button', '.ui-menu-item', '.ui-autocomplete li',
    'span.like', 'span.reply', 'span.retweet', 'span.share',
    '.hitarea', 'li.folder > span', 'li.file > span', '.folder', '.file'
  ].join(',');

  function deriveIconLabel(el) {
    // Tree expand/collapse hitarea: pair with sibling folder name
    if (el.classList && el.classList.contains('hitarea')) {
      const li = el.closest('li');
      const fld = li ? li.querySelector(':scope > span.folder, :scope > span') : null;
      const fname = fld ? (fld.innerText || '').trim() : '';
      const act = el.classList.contains('collapsable-hitarea') ? 'collapse' : 'expand';
      return (act + ' ' + fname).trim();
    }
    // Social media / card icon buttons: pair with card username & post index + active state
    const media = el.closest('.media');
    const raw = (el.id || el.getAttribute('title') || (el.className || '').toString() || '').trim();
    const base = raw ? raw.replace(/[-_]+/g, ' ').replace(/\s+/g, ' ').trim() : 'action';
    if (media) {
      const user = (media.querySelector('.username')?.innerText || '').trim();
      const idx = media.getAttribute('data-result') || '';
      const clicked = el.classList.contains('clicked') ? ' [DONE]' : '';
      const cleanBase = base.replace(/\bclicked\b/gi, '').trim();
      return (cleanBase + ' post#' + idx + ' ' + user + clicked).trim();
    }
    return base;
  }

  const marked = new Set();
  for (const el of area.querySelectorAll(explicitSels)) {
    if (el.matches('button,a,input,select,textarea')) continue;
    if (el.querySelector('button,a,input,select,textarea')) continue;
    el.setAttribute('role', 'button');
    el.setAttribute('tabindex', '0');
    el.setAttribute('data-mw-shim', '1');
    const txt = (el.innerText || el.textContent || '').trim();
    if (!txt) {
      el.setAttribute('aria-label', deriveIconLabel(el));
    }
    marked.add(el);
  }

  // Fallback: any visible leaf/compact element with cursor:pointer not inside an already-marked element
  for (const el of area.querySelectorAll('div, span, li, td')) {
    if (el.matches('button,a,input,select,textarea,[data-mw-shim="1"]')) continue;
    if (el.querySelector('button,a,input,select,textarea,[data-mw-shim="1"]')) continue;
    let anc = el.parentElement;
    let skip = false;
    while (anc && anc !== area) {
      if (marked.has(anc)) { skip = true; break; }
      anc = anc.parentElement;
    }
    if (skip) continue;
    const st = window.getComputedStyle(el);
    if (st && st.cursor === 'pointer') {
      const txt = (el.innerText || el.textContent || '').trim();
      if (txt.length > 0 && txt.length < 140) {
        el.setAttribute('role', 'button');
        el.setAttribute('tabindex', '0');
        el.setAttribute('data-mw-shim', '1');
        marked.add(el);
      } else if (!txt && (el.id || el.className)) {
        const r = el.getBoundingClientRect();
        if (r.width >= 6 && r.height >= 6) {
          el.setAttribute('role', 'button');
          el.setAttribute('tabindex', '0');
          el.setAttribute('aria-label', deriveIconLabel(el));
          el.setAttribute('data-mw-shim', '1');
          marked.add(el);
        }
      }
    }
  }
}
"""


def ensure_miniwob_assets(cache_dir: Path = CACHE_DIR) -> Path:
    """Return path to `miniwob/html`, cloning official repo shallowly if needed."""
    html_dir = cache_dir / "miniwob" / "html"
    if (html_dir / "core" / "core.js").exists():
        return html_dir
    cache_dir.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["git", "clone", "--depth", "1", MINIWOB_REPO_URL, str(cache_dir)],
        check=True,
        capture_output=True,
        text=True,
    )
    if not (html_dir / "core" / "core.js").exists():
        raise RuntimeError(f"MiniWoB++ assets missing after clone at {html_dir}")
    return html_dir


def list_miniwob_tasks(cache_dir: Path = CACHE_DIR) -> List[str]:
    html_dir = ensure_miniwob_assets(cache_dir)
    return sorted(p.stem for p in (html_dir / "miniwob").glob("*.html"))


class MiniWoBStaticServer:
    """Ephemeral quiet HTTP server serving official `miniwob/html` static assets."""

    def __init__(self, html_dir: Optional[Path] = None, host: str = "127.0.0.1", port: int = 0) -> None:
        self.html_dir = html_dir or ensure_miniwob_assets()
        self.host = host

        class QuietHandler(http.server.SimpleHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                pass

        handler = functools.partial(QuietHandler, directory=str(self.html_dir))
        self._httpd = http.server.ThreadingHTTPServer((host, port), handler)
        self.port = self._httpd.server_address[1]
        self.base_url = f"http://{self.host}:{self.port}"
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    def start(self) -> "MiniWoBStaticServer":
        self._thread.start()
        return self

    def stop(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()

    def __enter__(self) -> "MiniWoBStaticServer":
        return self.start()

    def __exit__(self, *args: Any) -> None:
        self.stop()


def start_miniwob_episode(page: Any, server: MiniWoBStaticServer, task_name: str, seed: int = 42) -> str:
    """Load an official MiniWoB++ task, seed deterministically, disable 10s timer, return utterance."""
    url = f"{server.base_url}/miniwob/{task_name}.html"
    page.goto(url, wait_until="networkidle")
    page.evaluate(
        """(seedStr) => {
            core.EPISODE_MAX_TIME = 1e9;
            if (typeof Math.seedrandom === 'function') Math.seedrandom(seedStr);
            core.startEpisodeReal();
        }""",
        str(seed),
    )
    page.wait_for_timeout(150)
    prepare_miniwob_dom(page)
    utterance = page.evaluate("() => (document.getElementById('query')?.innerText || '').trim()")
    return str(utterance or "").strip()


def prepare_miniwob_dom(page: Any) -> None:
    """Run the non-invasive accessibility shim before compiling a PageCard."""
    try:
        page.evaluate(MINIWOB_A11Y_SHIM_JS)
    except Exception:
        pass


def read_miniwob_reward(page: Any) -> Tuple[bool, float, str]:
    """Read official MiniWoB++ termination flag and raw reward (`> 0` is pass)."""
    res = page.evaluate(
        """() => ({
            done: Boolean(window.WOB_DONE_GLOBAL),
            raw_reward: Number(window.WOB_RAW_REWARD_GLOBAL || 0),
            reward: Number(window.WOB_REWARD_GLOBAL || 0),
            reason: String(window.WOB_REWARD_REASON || '')
        })"""
    )
    return bool(res["done"]), float(res["raw_reward"]), str(res["reason"])
