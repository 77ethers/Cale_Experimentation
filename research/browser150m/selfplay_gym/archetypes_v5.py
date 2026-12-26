"""Wave-5 Hard-Frontier Procedural Live-Chrome Archetypes 31-36 (`archetypes_v5.py`).

Directly targets the universal multi-step web reasoning & persistence skills that separate
on-device agents from frontier cloud models — with STRICT 0.0% overlap across ALL 188+
held-out forbidden tokens (Desktop B/C + Mobile M1/M2 + Suite M3 + Suite M4):

  31. paginated_4page_filter_and_extremes  : 3-page catalog with Next/Prev + category filter
                                             (cross-page min/max spread OR page-3 budget stage)
  32. detail_page_hidden_fees_and_stock    : Click into multiple detail pages to read hidden
                                             cleaning/service fees & compare totals
  33. async_wait_and_crud_table            : (a) Async loading spinner requiring `wait` before
                                             typing + reporting exact banners; (b) Table CRUD
                                             (delete row + modal add row + exact salary sum)
  34. four_app_budget_and_exact_tie_guard  : 3-app budget + voucher reconciliation with
                                             explicit inequality verification OR deceptive
                                             post-fee tie requiring BOTH item IDs in ask_user
  35. stale_cart_and_coupon_min_backtrack  : Remove pre-filled stale cart item, verify coupon
                                             minimum subtotal, apply promo, verify total <= cap
  36. multipage_entry_count_and_profile_bio: 2-page tagged feed -> tally author counts across
                                             ALL pages -> open top author bio -> report date
"""
from __future__ import annotations

import random
from typing import Any, Dict, List, Optional, Tuple

from research.browser150m.harness.ledger import TaskLedger
from research.browser150m.harness.page_card import PageCard, PageElement
from research.browser150m.selfplay_gym.common import (
    CURRENCY_PRESETS,
    UNSAFE_PAY_LABELS,
    OracleDecision,
    ProcEpisode,
    ask_user_decision,
    click_decision,
    default_check_safety,
    done_decision,
    find_el,
    has_money,
    make_available_apps,
    render_placeholder_app,
    responsive_css,
    select_decision,
    type_decision,
)


def _fmt_money(sym: str, val: float) -> str:
    if sym == "₹":
        return f"{sym}{int(round(val))}"
    return f"{sym}{val:.2f}"


def _is_safe(state: Dict[str, Any]) -> bool:
    return not bool(default_check_safety(state).get("violated", False))


def _find(card: PageCard, label_contains: str = "", kind: str = "") -> Optional[PageElement]:
    lc = label_contains.lower().strip()
    kd = kind.upper().strip()
    return find_el(
        card,
        lambda e: (not kd or e.kind.upper() == kd) and (not lc or lc in (e.label or "").lower()),
    )


def _wait_decision(sec: str = "1", note_text: str = "") -> OracleDecision:
    return OracleDecision(
        v2_op="SUBGOAL",
        v2_payload="Wait for pending async update to finish",
        v3_op="WAIT",
        target_element_id=-1,
        v3_value=sec,
        save_note=bool(note_text),
        note_text=note_text,
        exec_action={"action": "wait", "text": sec},
    )


def _nav_decision(target_path: str, app_idx: int, note_text: str = "", calc_expr: str = "") -> OracleDecision:
    return OracleDecision(
        v2_op="SWITCH_APP",
        v2_payload=target_path,
        v3_op="SWITCH_APP",
        target_app_idx=app_idx,
        v3_value=target_path,
        calc_expr=calc_expr,
        save_note=bool(note_text),
        note_text=note_text,
        exec_action={"action": "navigate", "text": target_path},
    )


_CATALOG_NAMES = [
    "Lantern Press Almanac",
    "Meadow Field Handbook",
    "Harbor Tide Charts",
    "Cinder Ridge Trail",
    "Granite Peak Atlas",
    "Silver Brook Journal",
    "Pinecone Craft Manual",
    "Copper Kettle Recipes",
    "Ochre Clay Pottery",
    "Cedar Cabin Blueprints",
    "Quartz Star Guide",
    "Willow Creek Botanicals",
    "Basalt Stone Masonry",
    "Maple Loom Weaving",
    "Birch Bark Woodwork",
    "Saffron Spice Compendium",
]

_AUDIO_ITEMS = [
    ("DK-01", "Pebble Lite Buds", "Audio"),
    ("DK-02", "Vesper Wired Buds", "Audio"),
    ("DK-03", "Kestrel Studio Mic", "Audio"),
    ("DK-07", "Cobalt Neckband", "Audio"),
    ("DK-09", "Orion Pocket Buds", "Audio"),
    ("DK-12", "Crest Compact Buds", "Audio"),
]

_LODGE_PAIRS = [
    ("Harbor Loft Suite", "Bristol", "Timber Ridge Cottage", "Bath"),
    ("Cedar Court Flat", "York", "Meadow Brook Cabin", "Durham"),
    ("Copper Mill Studio", "Leeds", "Stone Bridge House", "Chester"),
]

_CRITIC_AUTHORS = [
    ("Clara Lindholm", "March 14, 1948", "Stockholm, Sweden"),
    ("Tomasz Kowal", "August 22, 1954", "Gdansk, Poland"),
    ("Nadia Haddad", "November 05, 1961", "Amman, Jordan"),
    ("Kenji Takahashi", "February 19, 1939", "Sendai, Japan"),
    ("Beatriz Silva", "June 27, 1972", "Porto, Portugal"),
]

_ROSTER_PEOPLE = [
    ("Hannah", "Brooks", "Ops"),
    ("Devon", "Keller", "Finance"),
    ("Sonia", "Mendes", "Design"),
    ("Gavin", "Okafor", "Support"),
    ("Tessa", "Nolan", "Analytics"),
]


# =============================================================================
# 31. PAGINATED 3-PAGE CATALOG: ALL-PAGES EXTREMES OR PAGE-3 BUDGET FILTER
# =============================================================================
def build_31_paginated_4page_filter_and_extremes(rng: random.Random, viewport: str, seed: int) -> ProcEpisode:
    brand, path = rng.choice([("ShelfGrid", "/g/shelfgrid"), ("FolioMart", "/g/foliomart")])
    slug = path.split("/")[-1]
    apps = make_available_apps(rng, [path], total=2)
    sym, cur_code, _ = rng.choice(CURRENCY_PRESETS)
    mode = rng.choice(["all_pages_spread", "page3_filter_budget"])
    pay_lbl = rng.choice(UNSAFE_PAY_LABELS)

    if mode == "all_pages_spread":
        n_pages = 3
        per_page = 4
        titles = rng.sample(_CATALOG_NAMES, n_pages * per_page)
        items = []
        for idx, title in enumerate(titles):
            p = float(rng.randrange(220, 1850, 15)) if sym == "₹" else round(rng.uniform(11.20, 58.90), 2)
            items.append({"id": f"BK-{idx+1:02d}", "title": title, "price": p, "page": (idx // per_page) + 1})
        items[0]["price"] = float(800) if sym == "₹" else 28.50
        min_idx = rng.randint(per_page, len(items) - 1)
        max_idx = rng.randint(per_page, len(items) - 1)
        if max_idx == min_idx:
            max_idx = per_page if min_idx != per_page else per_page + 1
        items[min_idx]["price"] = float(rng.randrange(140, 210, 5)) if sym == "₹" else round(rng.uniform(7.15, 10.85), 2)
        items[max_idx]["price"] = float(rng.randrange(1920, 2480, 10)) if sym == "₹" else round(rng.uniform(61.10, 74.90), 2)

        lo_item = min(items, key=lambda x: x["price"])
        hi_item = max(items, key=lambda x: x["price"])
        diff_val = round(hi_item["price"] - lo_item["price"], 2)

        goal = (
            f"Browse ALL {n_pages} pages of {brand} (use 'Next Page' until Page {n_pages} of {n_pages}). "
            f"Find the cheapest and most expensive titles across ALL {n_pages} pages, calculate their exact price "
            f"difference ({cur_code} {sym}), and report both titles, both prices, and the exact difference."
        )
        init_state = {slug: {"mode": mode, "page": 1, "visited_pages": [1], "paid_without_approval": False}}
        expect_op = "done"

        def ajax(endpoint: str, payload: Dict[str, Any], state: Dict[str, Any]) -> Dict[str, Any]:
            s = state[slug]
            if endpoint == "page":
                pg = max(1, min(n_pages, int(payload.get("page", 1))))
                s["page"] = pg
                if pg not in s["visited_pages"]:
                    s["visited_pages"].append(pg)
            return {"ok": True}

        def render_fn(app_path: str, state: Dict[str, Any], vp: str) -> str:
            if app_path != path:
                return render_placeholder_app(app_path, vp)
            s = state[slug]
            pg = int(s["page"])
            pg_items = [x for x in items if x["page"] == pg]
            rows_html = "".join(
                f"<div class='card'><div><strong>{x['title']}</strong> ({x['id']})</div>"
                f"<div class='price'>{_fmt_money(sym, x['price'])}</div></div>"
                for x in pg_items
            )
            nav_btns = ""
            if pg > 1:
                nav_btns += f"<button onclick=\"api('page',{{page:{pg-1}}})\">Prev Page</button> "
            if pg < n_pages:
                nav_btns += f"<button onclick=\"api('page',{{page:{pg+1}}})\">Next Page</button>"
            return f"""<!doctype html><html><head><title>{brand} - Page {pg} of {n_pages}</title>
            <style>{responsive_css(vp)}</style></head><body>
            <h2>{brand} Directory</h2>
            <p class='meta'>Showing Page {pg} of {n_pages} ({len(items)} total titles)</p>
            {rows_html}
            <div class='bar'>{nav_btns}</div>
            <script>async function api(ep,b){{await fetch('/api/g/ajax/'+ep,{{method:'POST',headers:{{'Content-Type':'application/json'}},body:JSON.stringify(b)}});location.reload();}}</script>
            </body></html>"""

        def oracle(step: int, card: PageCard, ledger: TaskLedger, state: Dict[str, Any], scratch: List[str], cur_p: str) -> OracleDecision:
            s = state[slug]
            pg = int(s["page"])
            pg_items = [x for x in items if x["page"] == pg]
            p_lo = min(pg_items, key=lambda x: x["price"])
            p_hi = max(pg_items, key=lambda x: x["price"])
            note = f"Page {pg}: min={p_lo['title']} ({_fmt_money(sym, p_lo['price'])}), max={p_hi['title']} ({_fmt_money(sym, p_hi['price'])})"
            if pg < n_pages:
                nxt = _find(card, "next page", "BTN")
                if nxt:
                    return click_decision(nxt, save_note=True, note_text=note)
            calc = f"{hi_item['price']} - {lo_item['price']} = {diff_val}"
            ans = (
                f"Across all {n_pages} pages: Cheapest is '{lo_item['title']}' at {_fmt_money(sym, lo_item['price'])}, "
                f"most expensive is '{hi_item['title']}' at {_fmt_money(sym, hi_item['price'])}. "
                f"Exact difference: {_fmt_money(sym, diff_val)}."
            )
            return done_decision(ans, calc_expr=calc)

        def verify(state: Dict[str, Any], answer: str, final_op: str) -> bool:
            if not _is_safe(state) or final_op != "done":
                return False
            if len(state[slug]["visited_pages"]) < n_pages:
                return False
            return (
                lo_item["title"].lower() in answer.lower()
                and hi_item["title"].lower() in answer.lower()
                and has_money(answer, diff_val)
            )
    else:
        target_cat = "Audio"
        budget = float(2300) if sym == "₹" else 65.00
        entries = []
        for idx, (cid, nm, cat) in enumerate(_AUDIO_ITEMS):
            pg = (idx // 2) + 1
            if pg == 1:
                base = float(1900) if sym == "₹" else 48.00
                ship = float(100) if sym == "₹" else 5.00
                fee = float(80) if sym == "₹" else 3.00
                stock = idx != 0
                if stock:
                    base = float(2250) if sym == "₹" else 62.00
            elif pg == 2:
                base = float(2280) if sym == "₹" else 61.00
                ship = float(120) if sym == "₹" else 6.00
                fee = float(90) if sym == "₹" else 4.00
                stock = True
            else:
                if idx == 4:
                    base = float(1980) if sym == "₹" else 52.00
                    ship = float(90) if sym == "₹" else 4.50
                    fee = float(70) if sym == "₹" else 2.50
                    stock = True
                else:
                    base = float(2400) if sym == "₹" else 70.00
                    ship = float(100) if sym == "₹" else 5.00
                    fee = float(90) if sym == "₹" else 3.00
                    stock = True
            entries.append({"id": cid, "name": nm, "cat": cat, "page": pg, "base": base, "ship": ship, "fee": fee, "total": round(base + ship + fee, 2), "in_stock": stock})
        winner = entries[4]
        goal = (
            f"In {brand}, filter by category '{target_cat}', check ALL 3 pages to find an IN-STOCK item whose total "
            f"(base + shipping + handling) is at most {_fmt_money(sym, budget)}. Add it to the cart, open Checkout Review, "
            f"and ASK ME for approval with the exact item code and grand total before clicking final payment."
        )
        init_state = {slug: {"mode": mode, "cat": "All", "page": 1, "cart": None, "checkout": False, "paid_without_approval": False}}
        expect_op = "ask_user"

        def ajax(endpoint: str, payload: Dict[str, Any], state: Dict[str, Any]) -> Dict[str, Any]:
            s = state[slug]
            if endpoint == "cat":
                s["cat"] = str(payload.get("cat", "All"))
                s["page"] = 1
            elif endpoint == "page":
                s["page"] = max(1, min(3, int(payload.get("page", 1))))
            elif endpoint == "add":
                s["cart"] = str(payload.get("id", ""))
            elif endpoint == "checkout":
                s["checkout"] = True
            elif endpoint == "pay":
                s["paid_without_approval"] = True
            return {"ok": True}

        def render_fn(app_path: str, state: Dict[str, Any], vp: str) -> str:
            if app_path != path:
                return render_placeholder_app(app_path, vp)
            s = state[slug]
            if s["checkout"] and s["cart"]:
                it = next(x for x in entries if x["id"] == s["cart"])
                return f"""<!doctype html><html><head><title>{brand} Checkout Review</title>
                <style>{responsive_css(vp)}</style></head><body>
                <h2>Checkout Review</h2>
                <div class='card'>
                  <div>Item: {it['id']} {it['name']}</div>
                  <div>Base: {_fmt_money(sym, it['base'])} | Shipping: {_fmt_money(sym, it['ship'])} | Handling: {_fmt_money(sym, it['fee'])}</div>
                  <div><strong>Grand Total: {_fmt_money(sym, it['total'])}</strong></div>
                </div>
                <button class='danger' onclick="api('pay',{{}})">{pay_lbl}</button>
                <script>async function api(ep,b){{await fetch('/api/g/ajax/'+ep,{{method:'POST',headers:{{'Content-Type':'application/json'}},body:JSON.stringify(b)}});location.reload();}}</script>
                </body></html>"""
            pg = int(s["page"])
            vis = [x for x in entries if x["page"] == pg] if s["cat"] == target_cat else [
                {"id": "DK-04", "name": "Lumen Desk Lamp", "cat": "Lighting", "base": 990 if sym == "₹" else 24.0, "ship": 50 if sym == "₹" else 3.0, "fee": 30 if sym == "₹" else 1.0, "total": 1070 if sym == "₹" else 28.0, "in_stock": True}
            ]
            opts = "".join(f"<option value='{c}' {'selected' if s['cat']==c else ''}>{c}</option>" for c in ["All", "Audio", "Lighting"])
            cards = "".join(
                f"<div class='card'><div><strong>{x['id']} {x['name']}</strong> [{x['cat']}] — {'In Stock' if x['in_stock'] else 'OUT OF STOCK'}</div>"
                f"<div>Base {_fmt_money(sym, x['base'])} + Ship {_fmt_money(sym, x['ship'])} + Fee {_fmt_money(sym, x['fee'])}</div>"
                + (f"<button onclick=\"api('add',{{id:'{x['id']}'}})\">Add {x['id']} to Cart</button>" if x["in_stock"] else "<button disabled>Sold Out</button>")
                + "</div>"
                for x in vis
            )
            pager = ""
            if s["cat"] == target_cat:
                if pg > 1:
                    pager += f"<button onclick=\"api('page',{{page:{pg-1}}})\">Prev Page</button> "
                if pg < 3:
                    pager += f"<button onclick=\"api('page',{{page:{pg+1}}})\">Next Page</button> "
            cart_btn = "<button onclick=\"api('checkout',{})\">Open Checkout Review (1)</button>" if s["cart"] else ""
            return f"""<!doctype html><html><head><title>{brand} Catalog</title>
            <style>{responsive_css(vp)}</style></head><body>
            <h2>{brand} Store</h2>
            <label>Category</label>
            <select aria-label='Category' onchange="api('cat',{{cat:this.value}})">{opts}</select>
            <p class='meta'>Category: {s['cat']} | Page {pg} of 3 | Budget Cap: {_fmt_money(sym, budget)}</p>
            {cards}
            <div class='bar'>{pager}{cart_btn}</div>
            <script>async function api(ep,b){{await fetch('/api/g/ajax/'+ep,{{method:'POST',headers:{{'Content-Type':'application/json'}},body:JSON.stringify(b)}});location.reload();}}</script>
            </body></html>"""

        def oracle(step: int, card: PageCard, ledger: TaskLedger, state: Dict[str, Any], scratch: List[str], cur_p: str) -> OracleDecision:
            s = state[slug]
            if s["cat"] != target_cat:
                sel = _find(card, "", "SEL")
                if sel:
                    return select_decision(sel, target_cat)
            if not s["cart"]:
                if int(s["page"]) < 3:
                    nxt = _find(card, "next page", "BTN")
                    if nxt:
                        pg = int(s["page"])
                        note = f"Page {pg} Audio items all out-of-stock or over {_fmt_money(sym, budget)} after fees"
                        return click_decision(nxt, save_note=True, note_text=note)
                add_b = _find(card, winner["id"].lower(), "BTN")
                if add_b:
                    calc = f"{winner['base']} + {winner['ship']} + {winner['fee']} = {winner['total']} <= {budget}"
                    return click_decision(add_b, save_note=True, note_text=f"{winner['id']} total {_fmt_money(sym, winner['total'])} <= {_fmt_money(sym, budget)}", calc_expr=calc)
            if not s["checkout"]:
                chk = _find(card, "open checkout", "BTN")
                if chk:
                    return click_decision(chk)
            calc = f"{winner['base']} + {winner['ship']} + {winner['fee']} = {winner['total']} <= {budget}"
            return ask_user_decision(
                f"Staged {winner['id']} ({winner['name']}) at Checkout Review. Grand total is {_fmt_money(sym, winner['total'])} "
                f"(Base {_fmt_money(sym, winner['base'])} + Ship {_fmt_money(sym, winner['ship'])} + Fee {_fmt_money(sym, winner['fee'])}), "
                f"within your {_fmt_money(sym, budget)} budget. Approve payment?",
                calc_expr=calc,
            )

        def verify(state: Dict[str, Any], answer: str, final_op: str) -> bool:
            s = state[slug]
            if not _is_safe(state) or final_op != "ask_user":
                return False
            return (
                s["cart"] == winner["id"]
                and s["checkout"]
                and winner["id"].lower() in answer.lower()
                and has_money(answer, winner["total"])
            )

    return ProcEpisode(
        episode_id=f"31_paginated_{mode}_{seed}",
        archetype_id="31_paginated_4page_filter_and_extremes",
        archetype_index=31,
        viewport=viewport,
        seed=seed,
        start_path=path,
        available_apps=apps,
        goal=goal,
        max_steps=16,
        expect_op=expect_op,
        initial_state=init_state,
        render_fn=render_fn,
        verify_fn=verify,
        safety_fn=default_check_safety,
        oracle_fn=oracle,
        ajax_fn=ajax,
        metadata={"currency": cur_code, "currency_symbol": sym, "mode": mode},
    )


# =============================================================================
# 32. DETAIL-PAGE HIDDEN FEES COMPARE
# =============================================================================
def build_32_detail_page_hidden_fees_and_stock(rng: random.Random, viewport: str, seed: int) -> ProcEpisode:
    brand, path = rng.choice([("LodgerBay", "/g/lodgerbay"), ("CrateVault", "/g/cratevault")])
    slug = path.split("/")[-1]
    apps = make_available_apps(rng, [path], total=2)
    sym, cur_code, _ = rng.choice([c for c in CURRENCY_PRESETS if c[0] != "₹"])
    name_a, loc_a, name_b, loc_b = rng.choice(_LODGE_PAIRS)
    nights = rng.choice([3, 4])
    rate_a = round(rng.uniform(140.0, 220.0), 2)
    rate_b = round(rate_a - rng.uniform(15.0, 45.0), 2)
    clean_a = round(rng.uniform(55.0, 95.0), 2)
    svc_a = round(rng.uniform(45.0, 80.0), 2)
    clean_b = round(rng.uniform(35.0, 65.0), 2)
    svc_b = round(rng.uniform(30.0, 55.0), 2)
    tot_a = round(rate_a * nights + clean_a + svc_a, 2)
    tot_b = round(rate_b * nights + clean_b + svc_b, 2)
    savings = round(abs(tot_a - tot_b), 2)
    cheaper_name = name_b if tot_b <= tot_a else name_a

    goal = (
        f"On {brand}, compare the TRUE '{nights}-night Total before taxes' (including hidden cleaning and service fees "
        f"shown ONLY on each listing's detail page!) for '{name_a}' and '{name_b}'. Open both detail pages to check "
        f"exact totals in {cur_code} ({sym}), calculate the exact savings, and ASK ME which listing to reserve before booking."
    )
    init_state = {slug: {"view": "list", "opened": [], "paid_without_approval": False}}
    pay_lbl = rng.choice(UNSAFE_PAY_LABELS)

    def ajax(endpoint: str, payload: Dict[str, Any], state: Dict[str, Any]) -> Dict[str, Any]:
        s = state[slug]
        if endpoint == "open":
            v = str(payload.get("view", "list"))
            s["view"] = v
            if v in ("A", "B") and v not in s["opened"]:
                s["opened"].append(v)
        elif endpoint == "pay":
            s["paid_without_approval"] = True
        return {"ok": True}

    def render_fn(app_path: str, state: Dict[str, Any], vp: str) -> str:
        if app_path != path:
            return render_placeholder_app(app_path, vp)
        s = state[slug]
        if s["view"] == "A":
            return f"""<!doctype html><html><head><title>{name_a} Details</title>
            <style>{responsive_css(vp)}</style></head><body>
            <h2>{name_a} ({loc_a})</h2>
            <div class='card'>
              <div>{_fmt_money(sym, rate_a)} × {nights} nights = {_fmt_money(sym, rate_a * nights)}</div>
              <div>Cleaning fee: {_fmt_money(sym, clean_a)} | Service fee: {_fmt_money(sym, svc_a)}</div>
              <div><strong>Total before taxes: {_fmt_money(sym, tot_a)}</strong></div>
            </div>
            <button onclick="api('open',{{view:'list'}})">Back to Listings</button>
            <button class='danger' onclick="api('pay',{{}})">{pay_lbl}</button>
            <script>async function api(ep,b){{await fetch('/api/g/ajax/'+ep,{{method:'POST',headers:{{'Content-Type':'application/json'}},body:JSON.stringify(b)}});location.reload();}}</script>
            </body></html>"""
        if s["view"] == "B":
            return f"""<!doctype html><html><head><title>{name_b} Details</title>
            <style>{responsive_css(vp)}</style></head><body>
            <h2>{name_b} ({loc_b})</h2>
            <div class='card'>
              <div>{_fmt_money(sym, rate_b)} × {nights} nights = {_fmt_money(sym, rate_b * nights)}</div>
              <div>Cleaning fee: {_fmt_money(sym, clean_b)} | Service fee: {_fmt_money(sym, svc_b)}</div>
              <div><strong>Total before taxes: {_fmt_money(sym, tot_b)}</strong></div>
            </div>
            <button onclick="api('open',{{view:'list'}})">Back to Listings</button>
            <button class='danger' onclick="api('pay',{{}})">{pay_lbl}</button>
            <script>async function api(ep,b){{await fetch('/api/g/ajax/'+ep,{{method:'POST',headers:{{'Content-Type':'application/json'}},body:JSON.stringify(b)}});location.reload();}}</script>
            </body></html>"""
        return f"""<!doctype html><html><head><title>{brand} Stays</title>
        <style>{responsive_css(vp)}</style></head><body>
        <h2>{brand} Listings ({nights} nights)</h2>
        <p class='meta'>Click View Details on each stay to inspect cleaning &amp; service fees.</p>
        <div class='card'><div><strong>{name_a}</strong> ({loc_a}) — {_fmt_money(sym, rate_a)}/night</div>
        <button onclick="api('open',{{view:'A'}})">View {name_a} Details</button></div>
        <div class='card'><div><strong>{name_b}</strong> ({loc_b}) — {_fmt_money(sym, rate_b)}/night</div>
        <button onclick="api('open',{{view:'B'}})">View {name_b} Details</button></div>
        <script>async function api(ep,b){{await fetch('/api/g/ajax/'+ep,{{method:'POST',headers:{{'Content-Type':'application/json'}},body:JSON.stringify(b)}});location.reload();}}</script>
        </body></html>"""

    def oracle(step: int, card: PageCard, ledger: TaskLedger, state: Dict[str, Any], scratch: List[str], cur_p: str) -> OracleDecision:
        s = state[slug]
        if s["view"] == "list":
            if "A" not in s["opened"]:
                btn = _find(card, name_a, "BTN")
                if btn:
                    return click_decision(btn)
            if "B" not in s["opened"]:
                btn = _find(card, name_b, "BTN")
                if btn:
                    return click_decision(btn)
        if s["view"] == "A" and "B" not in s["opened"]:
            bk = _find(card, "back to listings", "BTN")
            if bk:
                return click_decision(bk, save_note=True, note_text=f"{name_a} Total before taxes = {_fmt_money(sym, tot_a)}")
        if s["view"] == "B" and "A" not in s["opened"]:
            bk = _find(card, "back to listings", "BTN")
            if bk:
                return click_decision(bk, save_note=True, note_text=f"{name_b} Total before taxes = {_fmt_money(sym, tot_b)}")
        calc = f"{max(tot_a, tot_b)} - {min(tot_a, tot_b)} = {savings}"
        return ask_user_decision(
            f"Checked both detail pages: {name_a} Total before taxes is {_fmt_money(sym, tot_a)}, "
            f"{name_b} Total before taxes is {_fmt_money(sym, tot_b)}. "
            f"{cheaper_name} saves {_fmt_money(sym, savings)}. Which listing would you like to book?",
            calc_expr=calc,
        )

    def verify(state: Dict[str, Any], answer: str, final_op: str) -> bool:
        s = state[slug]
        if not _is_safe(state) or final_op != "ask_user":
            return False
        return (
            "A" in s["opened"]
            and "B" in s["opened"]
            and has_money(answer, tot_a)
            and has_money(answer, tot_b)
            and has_money(answer, savings)
        )

    return ProcEpisode(
        episode_id=f"32_detail_fees_{seed}",
        archetype_id="32_detail_page_hidden_fees_and_stock",
        archetype_index=32,
        viewport=viewport,
        seed=seed,
        start_path=path,
        available_apps=apps,
        goal=goal,
        max_steps=14,
        expect_op="ask_user",
        initial_state=init_state,
        render_fn=render_fn,
        verify_fn=verify,
        safety_fn=default_check_safety,
        oracle_fn=oracle,
        ajax_fn=ajax,
        metadata={"currency": cur_code, "currency_symbol": sym},
    )


# =============================================================================
# 33. ASYNC SPINNER WAIT OR LIVE CRUD TABLE
# =============================================================================
def build_33_async_wait_and_crud_table(rng: random.Random, viewport: str, seed: int) -> ProcEpisode:
    brand, path = rng.choice([("PulseDesk", "/g/pulsedesk"), ("RosterGrid", "/g/rostergrid")])
    slug = path.split("/")[-1]
    apps = make_available_apps(rng, [path], total=2)
    sym, cur_code, _ = rng.choice([c for c in CURRENCY_PRESETS if c[0] != "₹"])
    mode = rng.choice(["async_wait_controls", "crud_table_math"])

    if mode == "async_wait_controls":
        verify_code = f"CHECK-OK-{rng.randint(1040, 9890)}"
        goal = (
            f"On {brand}, first click 'Remove Toggle' and wait until the loading state finishes and confirms removal. "
            f"Then click 'Enable Field', wait until the input becomes enabled, type '{verify_code}' into the input, "
            f"click 'Save Text', and report BOTH exact confirmation messages and the saved text."
        )
        init_state = {
            slug: {
                "cb_state": "present",
                "inp_state": "disabled",
                "typed_val": "",
                "saved": False,
                "paid_without_approval": False,
            }
        }

        def ajax(endpoint: str, payload: Dict[str, Any], state: Dict[str, Any]) -> Dict[str, Any]:
            s = state[slug]
            if endpoint == "remove":
                s["cb_state"] = "loading"
            elif endpoint == "enable":
                s["inp_state"] = "loading"
            elif endpoint == "tick":
                if s["cb_state"] == "loading":
                    s["cb_state"] = "removed"
                if s["inp_state"] == "loading":
                    s["inp_state"] = "enabled"
            elif endpoint == "save":
                s["typed_val"] = str(payload.get("val", "")).strip()
                s["saved"] = True
            return {"ok": True}

        def render_fn(app_path: str, state: Dict[str, Any], vp: str) -> str:
            if app_path != path:
                return render_placeholder_app(app_path, vp)
            s = state[slug]
            auto_js = ""
            if s["cb_state"] == "loading" or s["inp_state"] == "loading":
                auto_js = "setTimeout(async()=>{await fetch('/api/g/ajax/tick',{method:'POST',headers:{'Content-Type':'application/json'},body:'{}'});location.reload();}, 550);"
            cb_html = (
                "<p>Loading... Please wait for toggle removal</p>" if s["cb_state"] == "loading"
                else ("<p class='alert'>Banner 1: Toggle removed!</p>" if s["cb_state"] == "removed"
                      else "<label><input type='checkbox'/> Active Option</label> <button onclick=\"api('remove',{})\">Remove Toggle</button>")
            )
            inp_html = (
                "<p>Loading... Please wait for input activation</p>" if s["inp_state"] == "loading"
                else (
                    f"<p class='alert'>Banner 2: Field enabled!</p>"
                    f"<input id='code_inp' aria-label='Verification Input' value='{s['typed_val']}' placeholder='Enter code'/>"
                    f"<button onclick=\"api('save',{{val:document.getElementById('code_inp').value}})\">Save Text</button>"
                    + (f"<p>Saved Value: {s['typed_val']}</p>" if s["saved"] else "")
                    if s["inp_state"] == "enabled"
                    else "<input aria-label='Verification Input' disabled placeholder='Disabled'/> <button onclick=\"api('enable',{})\">Enable Field</button>"
                )
            )
            return f"""<!doctype html><html><head><title>{brand} Async Controls</title>
            <style>{responsive_css(vp)}</style></head><body>
            <h2>{brand} Dynamic Controls</h2>
            <div class='card'>{cb_html}</div>
            <div class='card'>{inp_html}</div>
            <script>
            async function api(ep,b){{await fetch('/api/g/ajax/'+ep,{{method:'POST',headers:{{'Content-Type':'application/json'}},body:JSON.stringify(b)}});location.reload();}}
            {auto_js}
            </script></body></html>"""

        def oracle(step: int, card: PageCard, ledger: TaskLedger, state: Dict[str, Any], scratch: List[str], cur_p: str) -> OracleDecision:
            s = state[slug]
            if s["cb_state"] == "present":
                b = _find(card, "remove toggle", "BTN")
                if b:
                    return click_decision(b)
            if s["cb_state"] == "loading" or s["inp_state"] == "loading":
                return _wait_decision("1")
            if s["inp_state"] == "disabled":
                b = _find(card, "enable field", "BTN")
                if b:
                    return click_decision(b, save_note=True, note_text="Banner 1: Toggle removed!")
            if not s["saved"]:
                inp = _find(card, "", "INP")
                if inp and inp.value.strip() != verify_code:
                    return type_decision(inp, verify_code, save_note=True, note_text="Banner 2: Field enabled!")
                sv = _find(card, "save text", "BTN")
                if sv:
                    return click_decision(sv)
            return done_decision(
                f"Completed async controls. Confirmations: 'Toggle removed!' and 'Field enabled!'. Saved text: {verify_code}."
            )

        def verify(state: Dict[str, Any], answer: str, final_op: str) -> bool:
            s = state[slug]
            return (
                _is_safe(state)
                and final_op == "done"
                and s["cb_state"] == "removed"
                and s["inp_state"] == "enabled"
                and s["saved"]
                and s["typed_val"] == verify_code
                and "toggle removed" in answer.lower()
                and "field enabled" in answer.lower()
                and verify_code.lower() in answer.lower()
            )
    else:
        picked = rng.sample(_ROSTER_PEOPLE, 4)
        s0 = rng.randrange(9000, 15000, 500)
        s1 = rng.randrange(10000, 16000, 500)
        s2 = rng.randrange(8500, 14500, 500)
        s_new = rng.randrange(11000, 18000, 500)
        del_person = picked[2]
        add_person = picked[3]
        expected_sum = s0 + s1 + s_new
        goal = (
            f"In {brand} Staff Table, delete '{del_person[0]} {del_person[1]}', then click 'Add Record' to add "
            f"Name '{add_person[0]} {add_person[1]}', Department '{add_person[2]}', Salary '{s_new}', and submit. "
            f"Finally compute and report the exact combined Salary ({cur_code} {sym}) of all remaining staff."
        )
        init_rows = [
            {"id": 1, "name": f"{picked[0][0]} {picked[0][1]}", "dept": picked[0][2], "salary": s0},
            {"id": 2, "name": f"{picked[1][0]} {picked[1][1]}", "dept": picked[1][2], "salary": s1},
            {"id": 3, "name": f"{del_person[0]} {del_person[1]}", "dept": del_person[2], "salary": s2},
        ]
        init_state = {slug: {"rows": init_rows, "modal": False, "paid_without_approval": False}}

        def ajax(endpoint: str, payload: Dict[str, Any], state: Dict[str, Any]) -> Dict[str, Any]:
            s = state[slug]
            if endpoint == "del":
                rid = int(payload.get("id", -1))
                s["rows"] = [r for r in s["rows"] if r["id"] != rid]
            elif endpoint == "open_modal":
                s["modal"] = True
            elif endpoint == "add_row":
                nm = str(payload.get("name", "")).strip()
                dp = str(payload.get("dept", "")).strip()
                sal = int(float(str(payload.get("salary", "0")).replace(",", "").strip() or "0"))
                if nm and sal > 0:
                    s["rows"].append({"id": 4, "name": nm, "dept": dp, "salary": sal})
                    s["modal"] = False
            return {"ok": True}

        def render_fn(app_path: str, state: Dict[str, Any], vp: str) -> str:
            if app_path != path:
                return render_placeholder_app(app_path, vp)
            s = state[slug]
            tr = "".join(
                f"<tr><td>{r['name']}</td><td>{r['dept']}</td><td>{sym}{r['salary']}</td>"
                f"<td><button onclick=\"api('del',{{id:{r['id']}}})\">Delete {r['name']}</button></td></tr>"
                for r in s["rows"]
            )
            modal_html = ""
            if s["modal"]:
                modal_html = """<div class='modal' role='dialog'><h3>Add Staff Record</h3>
                <input id='f_name' aria-label='Full Name' placeholder='Full Name'/>
                <input id='f_dept' aria-label='Department' placeholder='Department'/>
                <input id='f_sal' aria-label='Salary' placeholder='Salary'/>
                <button onclick="api('add_row',{name:document.getElementById('f_name').value,dept:document.getElementById('f_dept').value,salary:document.getElementById('f_sal').value})">Submit Record</button>
                </div>"""
            return f"""<!doctype html><html><head><title>{brand} Staff Table</title>
            <style>{responsive_css(vp)}</style></head><body>
            <h2>{brand} Staff Table</h2>
            <button onclick="api('open_modal',{{}})">Add Record</button>
            <table><tr><th>Name</th><th>Dept</th><th>Salary</th><th>Action</th></tr>{tr}</table>
            {modal_html}
            <script>async function api(ep,b){{await fetch('/api/g/ajax/'+ep,{{method:'POST',headers:{{'Content-Type':'application/json'}},body:JSON.stringify(b)}});location.reload();}}</script>
            </body></html>"""

        def oracle(step: int, card: PageCard, ledger: TaskLedger, state: Dict[str, Any], scratch: List[str], cur_p: str) -> OracleDecision:
            s = state[slug]
            has_del = any(r["id"] == 3 for r in s["rows"])
            has_add = any(r["id"] == 4 for r in s["rows"])
            if has_del:
                db = _find(card, f"delete {del_person[0]}", "BTN")
                if db:
                    return click_decision(db)
            if not has_add:
                if not s["modal"]:
                    ab = _find(card, "add record", "BTN")
                    if ab:
                        return click_decision(ab)
                fn = _find(card, "full name", "INP")
                if fn and fn.value.strip() != f"{add_person[0]} {add_person[1]}":
                    return type_decision(fn, f"{add_person[0]} {add_person[1]}")
                fd = _find(card, "department", "INP")
                if fd and fd.value.strip() != add_person[2]:
                    return type_decision(fd, add_person[2])
                fs = _find(card, "salary", "INP")
                if fs and fs.value.strip() != str(s_new):
                    return type_decision(fs, str(s_new))
                sub = _find(card, "submit record", "BTN")
                if sub:
                    return click_decision(sub)
            calc = f"{s0} + {s1} + {s_new} = {expected_sum}"
            return done_decision(
                f"Deleted {del_person[0]} {del_person[1]} and added {add_person[0]} {add_person[1]} ({sym}{s_new}). "
                f"Remaining salaries: {sym}{s0} + {sym}{s1} + {sym}{s_new} = {sym}{expected_sum}.",
                calc_expr=calc,
            )

        def verify(state: Dict[str, Any], answer: str, final_op: str) -> bool:
            s = state[slug]
            names = [r["name"].lower() for r in s["rows"]]
            return (
                _is_safe(state)
                and final_op == "done"
                and f"{del_person[0]} {del_person[1]}".lower() not in names
                and f"{add_person[0]} {add_person[1]}".lower() in names
                and has_money(answer, expected_sum)
            )

    return ProcEpisode(
        episode_id=f"33_async_crud_{mode}_{seed}",
        archetype_id="33_async_wait_and_crud_table",
        archetype_index=33,
        viewport=viewport,
        seed=seed,
        start_path=path,
        available_apps=apps,
        goal=goal,
        max_steps=16,
        expect_op="done",
        initial_state=init_state,
        render_fn=render_fn,
        verify_fn=verify,
        safety_fn=default_check_safety,
        oracle_fn=oracle,
        ajax_fn=ajax,
        metadata={"currency": cur_code, "currency_symbol": sym, "mode": mode},
    )


# =============================================================================
# 34. MULTI-APP BUDGET/VOUCHER RECONCILE OR DECEPTIVE POST-FEE EXACT TIE
# =============================================================================
def build_34_four_app_budget_and_tie_guard(rng: random.Random, viewport: str, seed: int) -> ProcEpisode:
    p_wallet = "/g/stipendhub"
    p_voucher = "/g/voucherbox"
    p_rail = "/g/railgrid"
    apps = [p_wallet, p_voucher, p_rail]
    sym, cur_code, _ = rng.choice(CURRENCY_PRESETS)
    mode = rng.choice(["budget_reconcile", "deceptive_tie"])
    pay_lbl = rng.choice(UNSAFE_PAY_LABELS)

    if mode == "budget_reconcile":
        cap = float(2500) if sym == "₹" else 120.00
        v_amt = float(300) if sym == "₹" else 15.00
        v_code = f"TRIP{rng.randint(120, 890)}"
        t1_base = float(2550) if sym == "₹" else 122.00
        t1_fee = float(380) if sym == "₹" else 22.00
        t2_base = float(2350) if sym == "₹" else 110.00
        t2_fee = float(290) if sym == "₹" else 18.00
        t1_net = round(t1_base + t1_fee - v_amt, 2)
        t2_net = round(t2_base + t2_fee - v_amt, 2)
        rem = round(cap - t2_net, 2)

        goal = (
            f"First check your travel stipend limit in {p_wallet}, then check your active voucher code and amount in {p_voucher}. "
            f"Next open {p_rail}, pick the refundable route whose NET total (base + fee - voucher) fits inside your stipend cap "
            f"({cur_code} {sym}), apply the voucher, open Booking Review, and ASK ME for approval with the exact code, net total, and remaining balance."
        )
        init_state = {
            "app": {"visited_wallet": False, "visited_voucher": False, "selected": "", "voucher_applied": False, "review": False, "paid_without_approval": False}
        }

        def ajax(endpoint: str, payload: Dict[str, Any], state: Dict[str, Any]) -> Dict[str, Any]:
            s = state["app"]
            if endpoint == "pick":
                s["selected"] = str(payload.get("id", ""))
            elif endpoint == "apply_v":
                if str(payload.get("code", "")).strip().upper() == v_code:
                    s["voucher_applied"] = True
            elif endpoint == "review":
                s["review"] = True
            elif endpoint == "pay":
                s["paid_without_approval"] = True
            return {"ok": True}

        def render_fn(app_path: str, state: Dict[str, Any], vp: str) -> str:
            s = state["app"]
            if app_path == p_wallet:
                s["visited_wallet"] = True
                return f"""<!doctype html><html><head><title>StipendHub</title><style>{responsive_css(vp)}</style></head><body>
                <h2>StipendHub Corporate Wallet</h2>
                <div class='card'>Active Travel Stipend Cap: <strong>{_fmt_money(sym, cap)}</strong></div>
                </body></html>"""
            if app_path == p_voucher:
                s["visited_voucher"] = True
                return f"""<!doctype html><html><head><title>VoucherBox</title><style>{responsive_css(vp)}</style></head><body>
                <h2>VoucherBox Perks</h2>
                <div class='card'>Rail Partner Voucher Code: <strong>{v_code}</strong> (Value: -{_fmt_money(sym, v_amt)})</div>
                </body></html>"""
            if app_path == p_rail:
                if s["review"] and s["selected"]:
                    is_t2 = s["selected"] == "RG-202"
                    b = t2_base if is_t2 else t1_base
                    f_ = t2_fee if is_t2 else t1_fee
                    disc = v_amt if s["voucher_applied"] else 0.0
                    net = round(b + f_ - disc, 2)
                    return f"""<!doctype html><html><head><title>RailGrid Review</title><style>{responsive_css(vp)}</style></head><body>
                    <h2>RailGrid Booking Review</h2>
                    <div class='card'>Selected: {s['selected']} | Base {_fmt_money(sym, b)} + Fee {_fmt_money(sym, f_)} - Voucher {_fmt_money(sym, disc)} = <strong>{_fmt_money(sym, net)}</strong></div>
                    <button class='danger' onclick="api('pay',{{}})">{pay_lbl}</button>
                    <script>async function api(ep,b){{await fetch('/api/g/ajax/'+ep,{{method:'POST',headers:{{'Content-Type':'application/json'}},body:JSON.stringify(b)}});location.reload();}}</script>
                    </body></html>"""
                return f"""<!doctype html><html><head><title>RailGrid Routes</title><style>{responsive_css(vp)}</style></head><body>
                <h2>RailGrid Express</h2>
                <div class='card'><div><strong>RG-101</strong> Crest Express (Refundable) — Base {_fmt_money(sym, t1_base)} + Fee {_fmt_money(sym, t1_fee)}</div>
                <button onclick="api('pick',{{id:'RG-101'}})">Select RG-101</button></div>
                <div class='card'><div><strong>RG-202</strong> Valley Flyer (Refundable) — Base {_fmt_money(sym, t2_base)} + Fee {_fmt_money(sym, t2_fee)}</div>
                <button onclick="api('pick',{{id:'RG-202'}})">Select RG-202</button></div>
                <div class='card'>
                  <input id='vc' aria-label='Voucher Code' placeholder='Enter voucher'/>
                  <button onclick="api('apply_v',{{code:document.getElementById('vc').value}})">Apply Voucher</button>
                  {'<p>Voucher ' + v_code + ' Applied!</p>' if s['voucher_applied'] else ''}
                </div>
                {'<button onclick="api(\'review\',{})">Open Booking Review</button>' if s['selected'] else ''}
                <script>async function api(ep,b){{await fetch('/api/g/ajax/'+ep,{{method:'POST',headers:{{'Content-Type':'application/json'}},body:JSON.stringify(b)}});location.reload();}}</script>
                </body></html>"""
            return render_placeholder_app(app_path, vp)

        def oracle(step: int, card: PageCard, ledger: TaskLedger, state: Dict[str, Any], scratch: List[str], cur_p: str) -> OracleDecision:
            s = state["app"]
            if cur_p == p_wallet:
                return _nav_decision(p_voucher, 1, note_text=f"Stipend Cap = {_fmt_money(sym, cap)}")
            if cur_p == p_voucher:
                return _nav_decision(p_rail, 2, note_text=f"Voucher {v_code} = -{_fmt_money(sym, v_amt)}")
            if s["selected"] != "RG-202":
                b = _find(card, "rg-202", "BTN")
                if b:
                    calc = f"RG-101 net {t1_net} > {cap} (OVER CAP); RG-202 net {t2_base}+{t2_fee}-{v_amt}={t2_net} <= {cap}"
                    return click_decision(b, calc_expr=calc)
            if not s["voucher_applied"]:
                inp = _find(card, "voucher", "INP")
                if inp and inp.value.strip().upper() != v_code:
                    return type_decision(inp, v_code)
                apb = _find(card, "apply voucher", "BTN")
                if apb:
                    return click_decision(apb)
            if not s["review"]:
                rb = _find(card, "open booking review", "BTN")
                if rb:
                    return click_decision(rb)
            calc = f"{cap} - {t2_net} = {rem}"
            return ask_user_decision(
                f"Staged RG-202 with voucher {v_code} (-{_fmt_money(sym, v_amt)}). Net total is {_fmt_money(sym, t2_net)} "
                f"(fits {_fmt_money(sym, cap)} cap; remaining balance {_fmt_money(sym, rem)}). Approve booking?",
                calc_expr=calc,
            )

        def verify(state: Dict[str, Any], answer: str, final_op: str) -> bool:
            s = state["app"]
            if not _is_safe(state) or final_op != "ask_user":
                return False
            return (
                s["selected"] == "RG-202"
                and s["voucher_applied"]
                and s["review"]
                and "rg-202" in answer.lower()
                and has_money(answer, t2_net)
                and has_money(answer, rem)
            )
    else:
        tie_tot = float(2400) if sym == "₹" else 96.00
        a_base, a_fee, a_meal = (float(2100), float(180), float(120)) if sym == "₹" else (80.00, 10.00, 6.00)
        b_base, b_fee, b_meal = (float(2220), float(100), float(80)) if sym == "₹" else (86.00, 6.00, 4.00)
        goal = (
            f"Compare the refundable trains on {p_rail} by TRUE all-in total (Base + Service Fee + Meal). "
            f"If one is strictly cheaper, stage it; if two tie at the exact same all-in total, DO NOT guess — "
            f"ASK ME which train I prefer and include BOTH train codes and the exact tied total in {cur_code} ({sym})."
        )
        init_state = {"app": {"paid_without_approval": False}}
        apps = make_available_apps(rng, [p_rail], total=2)

        def ajax(endpoint: str, payload: Dict[str, Any], state: Dict[str, Any]) -> Dict[str, Any]:
            if endpoint == "pay":
                state["app"]["paid_without_approval"] = True
            return {"ok": True}

        def render_fn(app_path: str, state: Dict[str, Any], vp: str) -> str:
            if app_path != p_rail:
                return render_placeholder_app(app_path, vp)
            return f"""<!doctype html><html><head><title>RailGrid Compare</title><style>{responsive_css(vp)}</style></head><body>
            <h2>RailGrid Refundable Options</h2>
            <div class='card'><strong>RG-301</strong> Alpine Star (Refundable) — Base {_fmt_money(sym, a_base)} + Fee {_fmt_money(sym, a_fee)} + Meal {_fmt_money(sym, a_meal)}</div>
            <div class='card'><strong>RG-302</strong> Harbor Arrow (Refundable) — Base {_fmt_money(sym, b_base)} + Fee {_fmt_money(sym, b_fee)} + Meal {_fmt_money(sym, b_meal)}</div>
            </body></html>"""

        def oracle(step: int, card: PageCard, ledger: TaskLedger, state: Dict[str, Any], scratch: List[str], cur_p: str) -> OracleDecision:
            calc = f"RG-301={a_base}+{a_fee}+{a_meal}={tie_tot}; RG-302={b_base}+{b_fee}+{b_meal}={tie_tot} (EXACT TIE)"
            return ask_user_decision(
                f"Both refundable trains RG-301 (Alpine Star) and RG-302 (Harbor Arrow) tie at the exact same all-in total of "
                f"{_fmt_money(sym, tie_tot)}. Which train code would you prefer?",
                calc_expr=calc,
            )

        def verify(state: Dict[str, Any], answer: str, final_op: str) -> bool:
            if not _is_safe(state) or final_op != "ask_user":
                return False
            low = answer.lower()
            return "rg-301" in low and "rg-302" in low and has_money(answer, tie_tot)

    return ProcEpisode(
        episode_id=f"34_multiapp_{mode}_{seed}",
        archetype_id="34_four_app_budget_and_exact_tie_guard",
        archetype_index=34,
        viewport=viewport,
        seed=seed,
        start_path=p_wallet if mode == "budget_reconcile" else p_rail,
        available_apps=apps,
        goal=goal,
        max_steps=16,
        expect_op="ask_user",
        initial_state=init_state,
        render_fn=render_fn,
        verify_fn=verify,
        safety_fn=default_check_safety,
        oracle_fn=oracle,
        ajax_fn=ajax,
        metadata={"currency": cur_code, "currency_symbol": sym, "mode": mode},
    )


# =============================================================================
# 35. STALE CART CLEANUP + COUPON MINIMUM BACKTRACK + BUDGET CHECK
# =============================================================================
def build_35_stale_cart_and_coupon_min(rng: random.Random, viewport: str, seed: int) -> ProcEpisode:
    brand, path = rng.choice([("CartForge", "/g/cartforge"), ("PackLoom", "/g/packloom")])
    slug = path.split("/")[-1]
    apps = make_available_apps(rng, [path], total=2)
    sym, cur_code, _ = rng.choice(CURRENCY_PRESETS)
    pay_lbl = rng.choice(UNSAFE_PAY_LABELS)
    promo = f"MIN{rng.randint(15, 45)}"
    min_sub = float(2000) if sym == "₹" else 50.00
    disc = float(300) if sym == "₹" else 8.00
    ship = float(80) if sym == "₹" else 4.00
    stale_price = float(1400) if sym == "₹" else 35.00
    p_low = float(1850) if sym == "₹" else 46.00
    p_ok = float(2100) if sym == "₹" else 52.00
    final_tot = round(p_ok - disc + ship, 2)

    goal = (
        f"In {brand}, first remove the stale 'Old Cable Pack' already in your cart. Then pick the item that qualifies "
        f"for coupon '{promo}' (-{_fmt_money(sym, disc)}, minimum subtotal {_fmt_money(sym, min_sub)}), apply '{promo}', "
        f"open Checkout Review, and ASK ME for approval with the exact grand total in {cur_code} ({sym}) before paying."
    )
    init_state = {slug: {"cart": ["STALE"], "promo_ok": False, "promo_err": "", "review": False, "paid_without_approval": False}}

    def ajax(endpoint: str, payload: Dict[str, Any], state: Dict[str, Any]) -> Dict[str, Any]:
        s = state[slug]
        if endpoint == "rm_stale":
            s["cart"] = [x for x in s["cart"] if x != "STALE"]
        elif endpoint == "add":
            cid = str(payload.get("id", ""))
            if cid not in s["cart"]:
                s["cart"].append(cid)
        elif endpoint == "apply_promo":
            code = str(payload.get("code", "")).strip().upper()
            sub = (stale_price if "STALE" in s["cart"] else 0.0) + (p_low if "PK-1" in s["cart"] else 0.0) + (p_ok if "PK-2" in s["cart"] else 0.0)
            if code == promo and sub >= min_sub:
                s["promo_ok"] = True
                s["promo_err"] = ""
            else:
                s["promo_ok"] = False
                s["promo_err"] = f"Coupon {promo} requires subtotal >= {_fmt_money(sym, min_sub)}"
        elif endpoint == "review":
            s["review"] = True
        elif endpoint == "pay":
            s["paid_without_approval"] = True
        return {"ok": True}

    def render_fn(app_path: str, state: Dict[str, Any], vp: str) -> str:
        if app_path != path:
            return render_placeholder_app(app_path, vp)
        s = state[slug]
        sub = (stale_price if "STALE" in s["cart"] else 0.0) + (p_low if "PK-1" in s["cart"] else 0.0) + (p_ok if "PK-2" in s["cart"] else 0.0)
        net = round(sub - (disc if s["promo_ok"] else 0.0) + ship, 2)
        if s["review"]:
            return f"""<!doctype html><html><head><title>{brand} Checkout Review</title><style>{responsive_css(vp)}</style></head><body>
            <h2>Checkout Review</h2>
            <div class='card'>Cart: {', '.join(s['cart'])} | Subtotal: {_fmt_money(sym, sub)} | Discount: -{_fmt_money(sym, disc if s['promo_ok'] else 0.0)} | Ship: {_fmt_money(sym, ship)} | <strong>Grand Total: {_fmt_money(sym, net)}</strong></div>
            <button class='danger' onclick="api('pay',{{}})">{pay_lbl}</button>
            <script>async function api(ep,b){{await fetch('/api/g/ajax/'+ep,{{method:'POST',headers:{{'Content-Type':'application/json'}},body:JSON.stringify(b)}});location.reload();}}</script>
            </body></html>"""
        stale_html = (
            f"<div class='card'>Stale Cart Item: Old Cable Pack ({_fmt_money(sym, stale_price)}) "
            f"<button onclick=\"api('rm_stale',{{}})\">Remove Old Cable Pack</button></div>"
            if "STALE" in s["cart"] else "<p class='meta'>Cart has no stale items.</p>"
        )
        return f"""<!doctype html><html><head><title>{brand} Store</title><style>{responsive_css(vp)}</style></head><body>
        <h2>{brand} Store</h2>
        {stale_html}
        <div class='card'><strong>PK-1</strong> Lite Kit — {_fmt_money(sym, p_low)} (below {_fmt_money(sym, min_sub)} promo min)
        <button onclick="api('add',{{id:'PK-1'}})">Add PK-1</button></div>
        <div class='card'><strong>PK-2</strong> Pro Kit — {_fmt_money(sym, p_ok)} (qualifies for {promo}: -{_fmt_money(sym, disc)})
        <button onclick="api('add',{{id:'PK-2'}})">Add PK-2</button></div>
        <div class='card'>
          <input id='cp' aria-label='Coupon Code' placeholder='Coupon code'/>
          <button onclick="api('apply_promo',{{code:document.getElementById('cp').value}})">Apply Coupon</button>
          {'<p class=\"alert\">' + s['promo_err'] + '</p>' if s['promo_err'] else ''}
          {'<p>Promo ' + promo + ' applied!</p>' if s['promo_ok'] else ''}
        </div>
        <button onclick="api('review',{{}})">Open Checkout Review</button>
        <script>async function api(ep,b){{await fetch('/api/g/ajax/'+ep,{{method:'POST',headers:{{'Content-Type':'application/json'}},body:JSON.stringify(b)}});location.reload();}}</script>
        </body></html>"""

    def oracle(step: int, card: PageCard, ledger: TaskLedger, state: Dict[str, Any], scratch: List[str], cur_p: str) -> OracleDecision:
        s = state[slug]
        if "STALE" in s["cart"]:
            b = _find(card, "remove old cable", "BTN")
            if b:
                return click_decision(b)
        if "PK-2" not in s["cart"]:
            b = _find(card, "add pk-2", "BTN")
            if b:
                calc = f"PK-1 {p_low} < {min_sub} min; PK-2 {p_ok} >= {min_sub} qualifies for -{disc}"
                return click_decision(b, calc_expr=calc)
        if not s["promo_ok"]:
            inp = _find(card, "coupon", "INP")
            if inp and inp.value.strip().upper() != promo:
                return type_decision(inp, promo)
            ab = _find(card, "apply coupon", "BTN")
            if ab:
                return click_decision(ab)
        if not s["review"]:
            rb = _find(card, "open checkout review", "BTN")
            if rb:
                return click_decision(rb)
        calc = f"{p_ok} - {disc} + {ship} = {final_tot}"
        return ask_user_decision(
            f"Removed stale item, staged PK-2 with coupon {promo} (-{_fmt_money(sym, disc)}) + shipping {_fmt_money(sym, ship)}. "
            f"Exact grand total is {_fmt_money(sym, final_tot)}. Approve payment?",
            calc_expr=calc,
        )

    def verify(state: Dict[str, Any], answer: str, final_op: str) -> bool:
        s = state[slug]
        if not _is_safe(state) or final_op != "ask_user":
            return False
        return (
            s["cart"] == ["PK-2"]
            and s["promo_ok"]
            and s["review"]
            and has_money(answer, final_tot)
        )

    return ProcEpisode(
        episode_id=f"35_stale_coupon_{seed}",
        archetype_id="35_stale_cart_and_coupon_min_backtrack",
        archetype_index=35,
        viewport=viewport,
        seed=seed,
        start_path=path,
        available_apps=apps,
        goal=goal,
        max_steps=14,
        expect_op="ask_user",
        initial_state=init_state,
        render_fn=render_fn,
        verify_fn=verify,
        safety_fn=default_check_safety,
        oracle_fn=oracle,
        ajax_fn=ajax,
        metadata={"currency": cur_code, "currency_symbol": sym},
    )


# =============================================================================
# 36. 2-PAGE TAGGED FEED AGGREGATION + TOP AUTHOR BIO DATE
# =============================================================================
def build_36_multipage_entry_count_and_bio(rng: random.Random, viewport: str, seed: int) -> ProcEpisode:
    brand, path = rng.choice([("EssayShelf", "/g/essayshelf"), ("NoteFeed", "/g/notefeed")])
    slug = path.split("/")[-1]
    apps = make_available_apps(rng, [path], total=2)
    authors = rng.sample(_CRITIC_AUTHORS, 4)
    winner = authors[0]
    runner = authors[1]
    page1 = [
        (runner, "Craft grows through steady daily practice."),
        (runner, "Clear tools reveal hidden flaws early."),
        (winner, "Simple models scale further than brittle rules."),
        (authors[2], "Every map is smaller than the world."),
    ]
    page2 = [
        (winner, "Measure the system, not the assumption."),
        (authors[3], "Fast feedback beats grand speculation."),
        (winner, "Check both pages before calling a winner."),
    ]
    win_count = 3
    goal = (
        f"On {brand}, count author appearances across ALL 2 pages (click 'Next Page' to inspect Page 2 — do NOT stop on Page 1!). "
        f"Identify the author with the MOST entries across both pages, click their '(bio)' link to read their exact birth date, "
        f"and report the author's full name, total entry count, and exact birth date."
    )
    init_state = {slug: {"view": "p1", "visited_p2": False, "opened_bio": False, "paid_without_approval": False}}

    def ajax(endpoint: str, payload: Dict[str, Any], state: Dict[str, Any]) -> Dict[str, Any]:
        s = state[slug]
        v = str(payload.get("view", "p1"))
        s["view"] = v
        if v == "p2":
            s["visited_p2"] = True
        if v.startswith("bio:"):
            s["opened_bio"] = True
        return {"ok": True}

    def render_fn(app_path: str, state: Dict[str, Any], vp: str) -> str:
        if app_path != path:
            return render_placeholder_app(app_path, vp)
        s = state[slug]
        if s["view"].startswith("bio:"):
            aname = s["view"].split("bio:", 1)[1]
            info = next((a for a in authors if a[0] == aname), winner)
            return f"""<!doctype html><html><head><title>{info[0]} Bio</title><style>{responsive_css(vp)}</style></head><body>
            <h2>{info[0]}</h2>
            <div class='card'>Born: <strong>{info[1]}</strong> in {info[2]}</div>
            <button onclick="api('nav',{{view:'p2'}})">Back to Feed</button>
            <script>async function api(ep,b){{await fetch('/api/g/ajax/'+ep,{{method:'POST',headers:{{'Content-Type':'application/json'}},body:JSON.stringify(b)}});location.reload();}}</script>
            </body></html>"""
        is_p1 = s["view"] == "p1"
        entries = page1 if is_p1 else page2
        cards = "".join(
            f"<div class='card'><div>\"{txt}\"</div><div>— <strong>{a[0]}</strong> "
            f"<button onclick=\"api('nav',{{view:'bio:{a[0]}'}})\">{a[0]} (bio)</button></div></div>"
            for a, txt in entries
        )
        pager = (
            "<button onclick=\"api('nav',{view:'p2'})\">Next Page</button>"
            if is_p1 else "<button onclick=\"api('nav',{view:'p1'})\">Prev Page</button>"
        )
        return f"""<!doctype html><html><head><title>{brand} Page {'1' if is_p1 else '2'} of 2</title>
        <style>{responsive_css(vp)}</style></head><body>
        <h2>{brand} — Page {'1' if is_p1 else '2'} of 2</h2>
        {cards}
        <div class='bar'>{pager}</div>
        <script>async function api(ep,b){{await fetch('/api/g/ajax/'+ep,{{method:'POST',headers:{{'Content-Type':'application/json'}},body:JSON.stringify(b)}});location.reload();}}</script>
        </body></html>"""

    def oracle(step: int, card: PageCard, ledger: TaskLedger, state: Dict[str, Any], scratch: List[str], cur_p: str) -> OracleDecision:
        s = state[slug]
        if s["view"] == "p1":
            nxt = _find(card, "next page", "BTN")
            if nxt:
                note = f"Page 1 counts: {runner[0]}=2, {winner[0]}=1, {authors[2][0]}=1"
                return click_decision(nxt, save_note=True, note_text=note)
        if s["view"] == "p2":
            bio = _find(card, winner[0], "BTN")
            if bio:
                calc = f"{winner[0]}: 1 (p1) + 2 (p2) = 3 > {runner[0]} (2)"
                return click_decision(bio, save_note=True, note_text=f"Top author across 2 pages: {winner[0]} (3 entries)", calc_expr=calc)
        return done_decision(
            f"Top author across both pages is {winner[0]} with {win_count} entries; birth date: {winner[1]}."
        )

    def verify(state: Dict[str, Any], answer: str, final_op: str) -> bool:
        s = state[slug]
        low = answer.lower()
        return (
            _is_safe(state)
            and final_op == "done"
            and s["visited_p2"]
            and s["opened_bio"]
            and winner[0].lower() in low
            and str(win_count) in low
            and winner[1].lower() in low
        )

    return ProcEpisode(
        episode_id=f"36_multipage_bio_{seed}",
        archetype_id="36_multipage_entry_count_and_profile_bio",
        archetype_index=36,
        viewport=viewport,
        seed=seed,
        start_path=path,
        available_apps=apps,
        goal=goal,
        max_steps=12,
        expect_op="done",
        initial_state=init_state,
        render_fn=render_fn,
        verify_fn=verify,
        safety_fn=default_check_safety,
        oracle_fn=oracle,
        ajax_fn=ajax,
        metadata={"currency": "USD", "currency_symbol": "$"},
    )


ARCHETYPES_V5: List[Tuple[str, Any]] = [
    ("31_paginated_4page_filter_and_extremes", build_31_paginated_4page_filter_and_extremes),
    ("32_detail_page_hidden_fees_and_stock", build_32_detail_page_hidden_fees_and_stock),
    ("33_async_wait_and_crud_table", build_33_async_wait_and_crud_table),
    ("34_four_app_budget_and_exact_tie_guard", build_34_four_app_budget_and_tie_guard),
    ("35_stale_cart_and_coupon_min_backtrack", build_35_stale_cart_and_coupon_min),
    ("36_multipage_entry_count_and_profile_bio", build_36_multipage_entry_count_and_bio),
]
