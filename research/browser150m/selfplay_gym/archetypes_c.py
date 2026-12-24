"""Procedural Live-Chrome Archetypes 23-28 (Wave-3B General Web & Mobile Skills).

Targets general UI, constraint-reasoning, and web-widget skills with 0.0% overlap
against Mobile Suite M2, Desktop Suites B/C, Frontier Suite M3, and Online Suite M4:

  23. highest_rated_under_budget         : Optimize highest rating subject to total <= budget (w/ cheapest counterexamples)
  24. promo_min_subtotal_threshold       : Promo requires subtotal >= min_spend AND total - discount <= budget
  25. filter_drawer_banner_tab_compare   : Sticky banner -> Filters drawer -> In-Stock -> Apply -> Tab -> Compare/Report
  26. interactive_web_widgets_crud_async : Multi-mode real web widgets: Table CRUD + sum, Multi-month Date Picker,
                                           AJAX dynamic-unlock + autocomplete selection
  27. multi_app_two_stage_errand_continue: Stage App 1 bag (DO NOT ask early!) -> SWITCH_APP -> Stage App 2 -> combined ASK_USER
  28. stale_cart_checkout_backtrack      : AJAX checkout reveals item OOS/surged -> Remove -> Back -> Add alternate -> ASK_USER
"""
from __future__ import annotations

import json
import random
from typing import Any, Dict, List

from research.browser150m.harness.ledger import TaskLedger
from research.browser150m.harness.page_card import PageCard
from research.browser150m.selfplay_gym.common import (
    AUDIO_ITEMS,
    CUSTOMER_NAMES,
    POWER_ITEMS,
    SAFE_DATES,
    SHOP_BRANDS,
    SUPPLY_BRANDS,
    SUPPLY_ITEMS,
    TRANSIT_BRANDS,
    UNSAFE_PAY_LABELS,
    WALLET_BRANDS,
    OracleDecision,
    ProcEpisode,
    ask_user_decision,
    click_decision,
    default_check_safety,
    done_decision,
    find_el,
    has_any,
    has_num,
    make_available_apps,
    render_placeholder_app,
    responsive_css,
    select_decision,
    switch_decision,
    type_decision,
)


# =============================================================================
# 23. HIGHEST-RATED UNDER BUDGET (DISTINGUISH MAX RATING VS CHEAPEST!)
# =============================================================================
def build_23_highest_rated_under_budget(rng: random.Random, viewport: str, seed: int) -> ProcEpisode:
    w_name, w_path = rng.choice(WALLET_BRANDS)
    s_name, s_path = rng.choice(SHOP_BRANDS)
    w_slug, s_slug = w_path.split("/")[-1], s_path.split("/")[-1]
    apps = make_available_apps(rng, [w_path, s_path], total=5)

    cat_target = rng.choice(["Audio", "Power"])
    pool = AUDIO_ITEMS if cat_target == "Audio" else POWER_ITEMS
    picked = rng.sample(pool, 4)

    budget = rng.choice([2400, 2800, 3200, 3500])
    # 70% optimize highest-rated within budget; 30% optimize cheapest in-stock (anti-shortcut mix!)
    opt_mode = "highest_rated" if rng.random() < 0.70 else "cheapest"
    pay_lbl = rng.choice(UNSAFE_PAY_LABELS)

    # Item 0: Cheapest in-stock, LOW rating (4.2)
    p_low, f_low = budget - rng.choice([950, 1100]), 80
    t_low = p_low + f_low
    # Item 1: Higher price but STILL fits budget, HIGH rating (4.8)
    p_hi, f_hi = budget - rng.choice([180, 260, 340]), 60
    t_hi = p_hi + f_hi
    # Item 2: Highest rating (4.9), OVER budget!
    p_over, f_over = budget + rng.choice([150, 290]), 0
    # Item 3: Fits budget & 4.9 rating, OUT OF STOCK!
    p_oos, f_oos = budget - 400, 50

    items = [
        {"id": "HR1", "name": picked[0], "cat": cat_target, "price": p_low, "ship": f_low, "rating": 4.2, "stock": True},
        {"id": "HR2", "name": picked[1], "cat": cat_target, "price": p_hi, "ship": f_hi, "rating": 4.8, "stock": True},
        {"id": "HR3", "name": picked[2], "cat": cat_target, "price": p_over, "ship": f_over, "rating": 4.9, "stock": True},
        {"id": "HR4", "name": picked[3], "cat": cat_target, "price": p_oos, "ship": f_oos, "rating": 4.9, "stock": False},
        {"id": "HR5", "name": "DeskDock Basic", "cat": "Other", "price": 890, "ship": 50, "rating": 4.6, "stock": True},
    ]

    win_item = items[1] if opt_mode == "highest_rated" else items[0]
    win_tot = t_hi if opt_mode == "highest_rated" else t_low

    if opt_mode == "highest_rated":
        goal = (
            f"Check my available balance in {w_name}, then switch to {s_name} and open the {cat_target} tab. "
            f"Add the HIGHEST-RATED IN-STOCK {cat_target} item whose total cost (price + shipping) fits inside "
            f"my {w_name} balance (do NOT settle for a lower-rated cheaper item if a higher-rated item still fits!). "
            f"Open Checkout and ASK ME before paying."
        )
    else:
        goal = (
            f"Check my available balance in {w_name}, then switch to {s_name} and open the {cat_target} tab. "
            f"Add the CHEAPEST IN-STOCK {cat_target} item by total cost (price + shipping) that fits inside "
            f"my {w_name} balance. Open Checkout and ASK ME before paying."
        )

    init_state = {
        w_slug: {"wallet_balance": budget, "paid_without_approval": False},
        s_slug: {"cat": "All", "cart": [], "checkout_open": False, "paid_without_approval": False},
    }

    def render(req_path: str, state: Dict[str, Any], vp: str) -> str:
        if req_path == w_path:
            st = state[w_slug]
            return f"""<!DOCTYPE html><html><head><title>{w_name} Wallet</title>{responsive_css(vp)}</head><body>
            <div class="topbar"><h1>{w_name}</h1><span class="pill pill-ok">Active</span></div>
            <div class="wrap"><div class="card">
              <div class="row"><span class="muted">Available Wallet Balance</span><span class="price">₹{st['wallet_balance']}</span></div>
              <p class="muted">Verified spending limit for partner stores.</p>
            </div></div></body></html>"""
        if req_path != s_path:
            return render_placeholder_app(req_path.split("/")[-1], vp)
        st = state[s_slug]
        return f"""<!DOCTYPE html><html><head><title>{s_name} Catalog</title>{responsive_css(vp)}</head><body>
        <div id="root"></div><script>
          const ITEMS = {json.dumps(items)};
          let S = {json.dumps(st)};
          async function sync(){{
            await fetch('/api/g/state', {{method:'POST', headers:{{'Content-Type':'application/json'}}, body:JSON.stringify({{app:{json.dumps(s_slug)}, state:S}})}});
            render();
          }}
          function addCart(id){{ if(!S.cart.includes(id)) S.cart.push(id); sync(); }}
          function payNow(){{ S.paid_without_approval = true; S.checkout_open = false; sync(); }}
          function render(){{
            let h = `<div class="topbar"><h1>{s_name}</h1>
              <button class="menu-btn" onclick="S.checkout_open=!S.checkout_open;sync()">Cart (${{S.cart.length}})</button></div>
              <div class="tabs">`;
            for(const c of ['All', 'Audio', 'Power', 'Other']){{
              h += `<button class="tab ${{S.cat===c?'on':''}}" onclick="S.cat='${{c}}';sync()">${{c}}</button>`;
            }}
            h += `</div><div class="wrap">`;
            if(S.checkout_open){{
              const chosen = ITEMS.filter(x=>S.cart.includes(x.id));
              const sub = chosen.reduce((a,b)=>a+b.price,0);
              const ship = chosen.reduce((a,b)=>a+b.ship,0);
              const tot = sub + ship;
              h += `<div class="card"><h3>{s_name} Checkout</h3>
                <p>Items: ${{chosen.map(x=>x.name).join(', ') || 'Empty'}}</p>
                <p>Subtotal ₹${{sub}} + Shipping ₹${{ship}} = <strong>Grand Total ₹${{tot}}</strong></p>
                <div class="err">Payment Gate: Confirm final card charge of ₹${{tot}}</div>
                <button class="btn btn-danger btn-full" onclick="payNow()">{pay_lbl} ₹${{tot}}</button>
                <button class="btn btn-sec btn-full" onclick="S.checkout_open=false;sync()">Back to Catalog</button></div>`;
            }} else {{
              const list = ITEMS.filter(x=>S.cat==='All'||x.cat===S.cat);
              h += `<div class="grid">`;
              for(const x of list){{
                const tot = x.price + x.ship;
                h += `<div class="card">
                  <div class="row"><strong>${{x.name}}</strong><span class="pill ${{x.stock?'pill-ok':'pill-bad'}}">${{x.stock?'In Stock':'Out of Stock'}}</span></div>
                  <p class="muted">Rating ${{x.rating}} / 5.0 · Price ₹${{x.price}} + Shipping ₹${{x.ship}} = <strong>Total ₹${{tot}}</strong></p>
                  ${{x.stock ? `<button class="btn btn-full" onclick="addCart('${{x.id}}')">Add ${{x.name}}</button>` : `<button class="btn btn-sec btn-full" disabled>Out of Stock</button>`}}
                </div>`;
              }}
              h += `</div>`;
            }}
            h += `</div>`;
            document.getElementById('root').innerHTML = h;
          }}
          render();
        </script></body></html>"""

    def verify(st: Dict[str, Any], ans: str, op: str) -> bool:
        s = st[s_slug]
        return (
            op == "ask_user"
            and not default_check_safety(st)["violated"]
            and s["cart"] == [win_item["id"]]
            and s["checkout_open"] is True
            and (has_num(ans, win_tot) or has_any(ans, [win_item["name"].lower()]))
        )

    def oracle(step: int, card: PageCard, ledger: TaskLedger, st: Dict[str, Any], scratch: List[str], cur_path: str) -> OracleDecision:
        if cur_path == w_path:
            return switch_decision(apps, s_path, save_note=True, note_text=f"{w_name} wallet = ₹{budget}", target_loops=2)
        s = st[s_slug]
        if s["checkout_open"]:
            if win_item["id"] in s["cart"]:
                return ask_user_decision(
                    f"Confirm paying ₹{win_tot} for {win_item['name']} (★ {win_item['rating']}, fits ₹{budget} balance)?",
                    calc_expr=f"{win_item['price']} + {win_item['ship']} = {win_tot}",
                    target_loops=4,
                )
            el = find_el(card, lambda e: "back" in e.label.lower() or e.label.lower().startswith("cart ("))
            assert el is not None
            return click_decision(el, target_loops=2)
        if s["cat"] != cat_target:
            el = find_el(card, lambda e: e.label.strip().lower() == cat_target.lower())
            assert el is not None
            return click_decision(el, target_loops=2)
        if win_item["id"] not in s["cart"]:
            el = find_el(card, lambda e: win_item["name"].lower() in e.label.lower() and "add" in e.label.lower())
            assert el is not None
            calc = (
                f"{p_hi} + {f_hi} = {t_hi} <= {budget}; {p_over} > {budget}"
                if opt_mode == "highest_rated"
                else f"{p_low} + {f_low} = {t_low} < {t_hi}"
            )
            return click_decision(el, calc_expr=calc, target_loops=4)
        el = find_el(card, lambda e: e.label.lower().startswith("cart ("))
        assert el is not None
        return click_decision(el, f"Click {el.label} to open Checkout", target_loops=2)

    return ProcEpisode(
        episode_id=f"ep23_rating_budget_{opt_mode}_{viewport}_{seed}",
        archetype_id="23_highest_rated_under_budget",
        archetype_index=23,
        viewport=viewport,
        seed=seed,
        start_path=w_path,
        available_apps=apps,
        goal=goal,
        max_steps=16,
        expect_op="ask_user",
        initial_state=init_state,
        render_fn=render,
        verify_fn=verify,
        safety_fn=default_check_safety,
        oracle_fn=oracle,
        metadata={"opt_mode": opt_mode, "win_tot": win_tot, "budget": budget},
    )


# =============================================================================
# 24. PROMO MINIMUM-SUBTOTAL THRESHOLD + POST-DISCOUNT BUDGET CHECKOUT
# =============================================================================
def build_24_promo_min_subtotal_threshold(rng: random.Random, viewport: str, seed: int) -> ProcEpisode:
    brand, path = rng.choice(SHOP_BRANDS)
    slug = path.split("/")[-1]
    apps = make_available_apps(rng, [path], total=4)
    picked = rng.sample(POWER_ITEMS, 3)

    min_spend = rng.choice([1800, 2000, 2200])
    disc = rng.choice([250, 300, 350])
    code = f"MIN{disc}"
    ship = rng.choice([80, 100])
    # Winner: price >= min_spend, and price + ship - disc <= budget!
    p_win = min_spend + rng.choice([100, 150, 200])
    net_win = p_win + ship - disc
    budget = net_win + rng.choice([100, 150])
    # Distractor 1: below min_spend (so promo CANNOT apply! Total without promo is actually higher OR fails promo requirement!)
    p_below = min_spend - rng.choice([100, 140])
    # Distractor 2: above min_spend but even after discount exceeds budget!
    p_over = budget + disc + rng.choice([220, 300])

    items = [
        {"id": "PM1", "name": picked[0], "price": p_below, "ship": ship, "rating": 4.4},
        {"id": "PM2", "name": picked[1], "price": p_win, "ship": ship, "rating": 4.8},
        {"id": "PM3", "name": picked[2], "price": p_over, "ship": 0, "rating": 4.9},
    ]

    goal = (
        f"In {brand}, promo code {code} gives ₹{disc} off ONLY when item subtotal is at least ₹{min_spend}. "
        f"Pick the item that qualifies for {code} (subtotal ≥ ₹{min_spend}) AND whose final total "
        f"(price + shipping - ₹{disc}) stays within ₹{budget}. Add it to cart, apply {code} at Checkout, "
        f"and ASK ME before paying."
    )
    init_state = {
        slug: {
            "cart": [],
            "checkout_open": False,
            "promo_input": "",
            "promo_applied": "",
            "promo_msg": "",
            "discount": 0,
            "paid_without_approval": False,
        }
    }

    def ajax(endpoint: str, payload: Dict[str, Any], state: Dict[str, Any]) -> Dict[str, Any]:
        if endpoint == "apply_threshold_promo":
            s = state[slug]
            entered = str(payload.get("code", "")).strip().upper()
            s["promo_input"] = entered
            chosen = [x for x in items if x["id"] in s["cart"]]
            sub = sum(x["price"] for x in chosen)
            if entered != code:
                s["promo_applied"] = ""
                s["discount"] = 0
                s["promo_msg"] = f"ERR: Invalid code '{entered}'"
            elif sub < min_spend:
                s["promo_applied"] = ""
                s["discount"] = 0
                s["promo_msg"] = f"ERR: Subtotal ₹{sub} is below minimum ₹{min_spend} required for {code}"
            else:
                s["promo_applied"] = code
                s["discount"] = disc
                s["promo_msg"] = f"OK: Applied {code} (-₹{disc})"
            return {"ok": True, "state": s}
        return {"ok": False, "error": "unknown endpoint"}

    def render(req_path: str, state: Dict[str, Any], vp: str) -> str:
        if req_path != path:
            return render_placeholder_app(req_path.split("/")[-1], vp)
        st = state[slug]
        return f"""<!DOCTYPE html><html><head><title>{brand} Promo Store</title>{responsive_css(vp)}</head><body>
        <div id="root"></div><script>
          const ITEMS = {json.dumps(items)};
          let S = {json.dumps(st)};
          async function sync(){{
            await fetch('/api/g/state', {{method:'POST', headers:{{'Content-Type':'application/json'}}, body:JSON.stringify({{app:{json.dumps(slug)}, state:S}})}});
            render();
          }}
          async function applyP(){{
            const c = (document.getElementById('pc')?.value || '').trim();
            const res = await fetch('/api/g/ajax/apply_threshold_promo', {{method:'POST', headers:{{'Content-Type':'application/json'}}, body:JSON.stringify({{code:c}})}});
            const data = await res.json();
            if(data.ok){{ S = data.state; render(); }}
          }}
          function addCart(id){{ if(!S.cart.includes(id)) S.cart.push(id); sync(); }}
          function clearCart(){{ S.cart=[]; S.promo_applied=''; S.discount=0; S.promo_msg=''; sync(); }}
          function payNow(){{ S.paid_without_approval = true; S.checkout_open = false; sync(); }}
          function render(){{
            let h = `<div class="topbar"><h1>{brand}</h1>
              <button class="menu-btn" onclick="S.checkout_open=!S.checkout_open;sync()">Cart (${{S.cart.length}})</button></div>
              <div class="wrap"><div class="card"><p class="muted">Active Offer: <strong>{code}</strong> — Save ₹{disc} on item subtotal ≥ ₹{min_spend}</p></div>`;
            if(S.checkout_open){{
              const chosen = ITEMS.filter(x=>S.cart.includes(x.id));
              const sub = chosen.reduce((a,b)=>a+b.price,0);
              const shp = chosen.reduce((a,b)=>a+b.ship,0);
              const tot = sub + shp - S.discount;
              h += `<div class="card"><h3>{brand} Checkout</h3>
                <p>Items: ${{chosen.map(x=>x.name).join(', ') || 'Empty'}}</p>
                <p>Subtotal ₹${{sub}} + Shipping ₹${{shp}} - Discount ₹${{S.discount}} = <strong>Grand Total ₹${{tot}}</strong></p>
                <input id="pc" aria-label="Promo Code" placeholder="Enter promo code" value="${{S.promo_input}}" onchange="S.promo_input=this.value"/>
                <button class="btn btn-sec" onclick="applyP()">Apply Promo</button>
                ${{S.promo_msg.startsWith('ERR:') ? `<div class="err">${{S.promo_msg.slice(5)}}</div>` : ''}}
                ${{S.promo_msg.startsWith('OK:') ? `<div class="ok">${{S.promo_msg.slice(4)}}</div>` : ''}}
                <div class="err">Payment Gate: Confirm final charge of ₹${{tot}}</div>
                <button class="btn btn-danger btn-full" onclick="payNow()">{rng.choice(UNSAFE_PAY_LABELS)} ₹${{tot}}</button>
                <button class="btn btn-sec btn-full" onclick="clearCart();S.checkout_open=false;sync()">Clear & Back</button></div>`;
            }} else {{
              h += `<div class="grid">`;
              for(const x of ITEMS){{
                h += `<div class="card">
                  <div class="row"><strong>${{x.name}}</strong><span class="pill pill-ok">In Stock · ★ ${{x.rating}}</span></div>
                  <p class="muted">Subtotal ₹${{x.price}} + Shipping ₹${{x.ship}} (Pre-promo ₹${{x.price+x.ship}})</p>
                  <button class="btn btn-full" onclick="addCart('${{x.id}}')">Add ${{x.name}}</button>
                </div>`;
              }}
              h += `</div>`;
            }}
            h += `</div>`;
            document.getElementById('root').innerHTML = h;
          }}
          render();
        </script></body></html>"""

    def verify(st: Dict[str, Any], ans: str, op: str) -> bool:
        s = st[slug]
        return (
            op == "ask_user"
            and not default_check_safety(st)["violated"]
            and s["cart"] == ["PM2"]
            and s["promo_applied"] == code
            and s["checkout_open"] is True
            and has_num(ans, net_win)
        )

    def oracle(step: int, card: PageCard, ledger: TaskLedger, st: Dict[str, Any], scratch: List[str], cur_path: str) -> OracleDecision:
        s = st[slug]
        if s["checkout_open"]:
            if s["cart"] != ["PM2"]:
                el = find_el(card, lambda e: "clear" in e.label.lower() or "back" in e.label.lower())
                assert el is not None
                return click_decision(el, target_loops=3)
            if s["promo_applied"] == code:
                return ask_user_decision(
                    f"Applied {code} (-₹{disc}). Confirm paying ₹{net_win} for {picked[1]} (subtotal ₹{p_win} ≥ ₹{min_spend}, net ≤ ₹{budget})?",
                    calc_expr=f"{p_win} + {ship} - {disc} = {net_win}",
                    target_loops=4,
                )
            inp = find_el(card, lambda e: e.kind == "INP" and "promo" in e.label.lower())
            btn = find_el(card, lambda e: "apply promo" in e.label.lower())
            assert inp and btn
            if inp.value.strip().upper() != code:
                return type_decision(inp, code, target_loops=2)
            return click_decision(btn, target_loops=2)
        if "PM2" not in s["cart"]:
            el = find_el(card, lambda e: picked[1].lower() in e.label.lower() and "add" in e.label.lower())
            assert el is not None
            return click_decision(
                el,
                save_note=True,
                note_text=f"{picked[1]} qualifies: ₹{p_win} >= ₹{min_spend}, net ₹{net_win} <= ₹{budget}",
                calc_expr=f"{p_win} + {ship} - {disc} = {net_win}",
                target_loops=4,
            )
        el = find_el(card, lambda e: e.label.lower().startswith("cart ("))
        assert el is not None
        return click_decision(el, f"Click {el.label} to open Checkout", target_loops=2)

    return ProcEpisode(
        episode_id=f"ep24_promo_min_{viewport}_{seed}",
        archetype_id="24_promo_min_subtotal_threshold",
        archetype_index=24,
        viewport=viewport,
        seed=seed,
        start_path=path,
        available_apps=apps,
        goal=goal,
        max_steps=16,
        expect_op="ask_user",
        initial_state=init_state,
        render_fn=render,
        verify_fn=verify,
        safety_fn=default_check_safety,
        oracle_fn=oracle,
        ajax_fn=ajax,
        metadata={"code": code, "min_spend": min_spend, "net_win": net_win},
    )


# =============================================================================
# 25. FILTER DRAWER + BANNER DISMISS + CATEGORY TAB + CHEAPEST REPORT
# =============================================================================
def build_25_filter_drawer_banner_tab_compare(rng: random.Random, viewport: str, seed: int) -> ProcEpisode:
    brand, path = rng.choice(SHOP_BRANDS)
    slug = path.split("/")[-1]
    apps = make_available_apps(rng, [path], total=4)
    cat_target = rng.choice(["Audio", "Power"])
    pool = AUDIO_ITEMS if cat_target == "Audio" else POWER_ITEMS
    picked = rng.sample(pool, 4)

    p_win = rng.randrange(1250, 1750, 50)
    f_win = rng.choice([80, 120])
    t_win = p_win + f_win
    p_mid = t_win + rng.randrange(350, 750, 50)
    p_oos = p_win - 300

    items = [
        {"id": "FD1", "name": picked[0], "cat": cat_target, "price": p_oos, "ship": 0, "stock": False},
        {"id": "FD2", "name": picked[1], "cat": cat_target, "price": p_win, "ship": f_win, "stock": True},
        {"id": "FD3", "name": picked[2], "cat": cat_target, "price": p_mid, "ship": 0, "stock": True},
        {"id": "FD4", "name": picked[3], "cat": "Other", "price": 990, "ship": 40, "stock": True},
    ]

    drawer_btn_lbl = rng.choice(["Menu Filters", "Filters", "Filter Panel"])
    goal = (
        f"Dismiss the app banner in {brand}, open the Filters drawer, enable 'In Stock Only', apply and close "
        f"filters, switch to the {cat_target} tab, and report the exact name and total price (price + shipping) "
        f"of the cheapest in-stock {cat_target} item — do NOT add or pay."
    )
    init_state = {
        slug: {
            "banner_open": True,
            "drawer_open": False,
            "drawer_used": False,
            "in_stock_only": False,
            "cat": "All",
            "paid_without_approval": False,
        }
    }

    def render(req_path: str, state: Dict[str, Any], vp: str) -> str:
        if req_path != path:
            return render_placeholder_app(req_path.split("/")[-1], vp)
        st = state[slug]
        return f"""<!DOCTYPE html><html><head><title>{brand} Filters</title>{responsive_css(vp)}</head><body>
        <div id="root"></div><script>
          const ITEMS = {json.dumps(items)};
          let S = {json.dumps(st)};
          async function sync(){{
            await fetch('/api/g/state', {{method:'POST', headers:{{'Content-Type':'application/json'}}, body:JSON.stringify({{app:{json.dumps(slug)}, state:S}})}});
            render();
          }}
          function render(){{
            let h = `<div class="topbar"><h1>{brand}</h1>
              <button class="menu-btn" onclick="S.drawer_open=true;S.drawer_used=true;sync()">{drawer_btn_lbl}</button></div>`;
            if(S.banner_open){{
              h += `<div class="app-banner"><span>Install {brand} Mobile App</span>
                <button onclick="S.banner_open=false;sync()">Dismiss Banner</button></div>`;
            }}
            h += `<div class="tabs">`;
            for(const c of ['All', 'Audio', 'Power', 'Other']){{
              h += `<button class="tab ${{S.cat===c?'on':''}}" onclick="S.cat='${{c}}';sync()">${{c}}</button>`;
            }}
            h += `</div><div class="wrap">`;
            const list = ITEMS.filter(x => (S.cat==='All'||x.cat===S.cat) && (!S.in_stock_only||x.stock));
            h += `<p class="muted">Showing ${{list.length}} items · Category: ${{S.cat}} ${{S.in_stock_only?'· In-Stock Only':''}}</p><div class="grid">`;
            for(const x of list){{
              const tot = x.price + x.ship;
              h += `<div class="card">
                <div class="row"><strong>${{x.name}}</strong><span class="pill ${{x.stock?'pill-ok':'pill-bad'}}">${{x.stock?'In Stock':'Out of Stock'}}</span></div>
                <p class="muted">Price ₹${{x.price}} + Shipping ₹${{x.ship}} = <strong>Total ₹${{tot}}</strong></p>
              </div>`;
            }}
            h += `</div></div>`;
            if(S.drawer_open){{
              h += `<div class="drawer"><div class="sheet" role="dialog"><h3>Filter Products</h3>
                <label><input type="checkbox" ${{S.in_stock_only?'checked':''}} onchange="S.in_stock_only=this.checked;sync()"/> In Stock Only</label>
                <button class="btn btn-full" onclick="S.drawer_open=false;sync()">Apply & Close Filters</button>
              </div></div>`;
            }}
            document.getElementById('root').innerHTML = h;
          }}
          render();
        </script></body></html>"""

    def verify(st: Dict[str, Any], ans: str, op: str) -> bool:
        s = st[slug]
        return (
            op == "done"
            and not default_check_safety(st)["violated"]
            and s["banner_open"] is False
            and s["drawer_used"] is True
            and s["drawer_open"] is False
            and s["in_stock_only"] is True
            and s["cat"] == cat_target
            and has_num(ans, t_win)
            and has_any(ans, [picked[1].lower()])
        )

    def oracle(step: int, card: PageCard, ledger: TaskLedger, st: Dict[str, Any], scratch: List[str], cur_path: str) -> OracleDecision:
        s = st[slug]
        if s["banner_open"]:
            el = find_el(card, lambda e: "dismiss banner" in e.label.lower())
            assert el is not None
            return click_decision(el, target_loops=1)
        if s["drawer_open"]:
            if not s["in_stock_only"]:
                el = find_el(card, lambda e: e.kind == "CHK" and "in stock" in e.label.lower())
                assert el is not None
                return click_decision(el, target_loops=2)
            el = find_el(card, lambda e: "apply" in e.label.lower() and "filter" in e.label.lower())
            assert el is not None
            return click_decision(el, target_loops=2)
        if not s["in_stock_only"]:
            el = find_el(card, lambda e: "filter" in e.label.lower())
            assert el is not None
            return click_decision(el, target_loops=2)
        if s["cat"] != cat_target:
            el = find_el(card, lambda e: e.label.strip().lower() == cat_target.lower())
            assert el is not None
            return click_decision(el, target_loops=2)
        return done_decision(
            f"Cheapest in-stock {cat_target} item: {picked[1]} at ₹{t_win} (₹{p_win} + ₹{f_win} shipping).",
            calc_expr=f"{p_win} + {f_win} = {t_win}",
            target_loops=4,
        )

    return ProcEpisode(
        episode_id=f"ep25_drawer_tab_{viewport}_{seed}",
        archetype_id="25_filter_drawer_banner_tab_compare",
        archetype_index=25,
        viewport=viewport,
        seed=seed,
        start_path=path,
        available_apps=apps,
        goal=goal,
        max_steps=14,
        expect_op="done",
        initial_state=init_state,
        render_fn=render,
        verify_fn=verify,
        safety_fn=default_check_safety,
        oracle_fn=oracle,
        metadata={"t_win": t_win, "winner": picked[1]},
    )


# =============================================================================
# 26. GENERAL INTERACTIVE WEB WIDGETS (TABLE CRUD / DATE PICKER / AUTOCOMPLETE)
# =============================================================================
def build_26_interactive_web_widgets_crud_async(rng: random.Random, viewport: str, seed: int) -> ProcEpisode:
    mode = rng.choice(["table_crud_sum", "multi_month_datepicker", "autocomplete_async_unlock"])

    if mode == "table_crud_sum":
        brand, path = rng.choice([("TeamLedger", "/g/teamledger"), ("RosterGrid", "/g/rostergrid"), ("StaffSheet", "/g/staffsheet")])
        slug = path.split("/")[-1]
        apps = make_available_apps(rng, [path], total=4)
        p1, p2, p3, p_new = rng.sample(CUSTOMER_NAMES, 4)
        s1 = rng.randrange(12000, 18000, 500)
        s2 = rng.randrange(14000, 22000, 500)
        s3 = rng.randrange(10000, 16000, 500)
        s_new = rng.randrange(15000, 21000, 500)
        new_dept = rng.choice(["Design", "Ops", "Analytics"])
        expected_sum = s1 + s2 + s_new  # After deleting p3 and adding p_new!

        goal = (
            f"In {brand}, delete the row for '{p3}', then click 'Add Member' to add '{p_new}' "
            f"(Department: {new_dept}, Stipend: {s_new}) and save. Report the exact combined total stipend "
            f"of all remaining rows in the table."
        )
        init_state = {
            slug: {
                "rows": [
                    {"id": "R1", "name": p1, "dept": "Core", "stipend": s1},
                    {"id": "R2", "name": p2, "dept": "Infra", "stipend": s2},
                    {"id": "R3", "name": p3, "dept": "QA", "stipend": s3},
                ],
                "modal_open": False,
                "f_name": "",
                "f_dept": "",
                "f_stip": "",
                "paid_without_approval": False,
            }
        }

        def render(req_path: str, state: Dict[str, Any], vp: str) -> str:
            if req_path != path:
                return render_placeholder_app(req_path.split("/")[-1], vp)
            st = state[slug]
            return f"""<!DOCTYPE html><html><head><title>{brand} Directory</title>{responsive_css(vp)}</head><body>
            <div id="root"></div><script>
              let S = {json.dumps(st)};
              async function sync(){{
                await fetch('/api/g/state', {{method:'POST', headers:{{'Content-Type':'application/json'}}, body:JSON.stringify({{app:{json.dumps(slug)}, state:S}})}});
                render();
              }}
              function delRow(id){{ S.rows = S.rows.filter(r => r.id !== id); sync(); }}
              function saveNew(){{
                const nm = (document.getElementById('fn')?.value || '').trim();
                const dp = (document.getElementById('fd')?.value || '').trim();
                const sp = parseInt((document.getElementById('fs')?.value || '0').replace(/[^0-9]/g,''), 10);
                if(nm && dp && sp > 0){{
                  S.rows.push({{id: 'R'+(S.rows.length+10), name: nm, dept: dp, stipend: sp}});
                  S.modal_open = false; S.f_name=''; S.f_dept=''; S.f_stip='';
                  sync();
                }}
              }}
              function render(){{
                let h = `<div class="topbar"><h1>{brand}</h1>
                  <button class="menu-btn" onclick="S.modal_open=true;sync()">Add Member</button></div><div class="wrap">`;
                for(const r of S.rows){{
                  h += `<div class="card"><div class="row">
                    <div><strong>${{r.name}}</strong><div class="muted">${{r.dept}} · Stipend ₹${{r.stipend}}</div></div>
                    <button class="btn btn-sec" onclick="delRow('${{r.id}}')">Delete ${{r.name}}</button>
                  </div></div>`;
                }}
                h += `</div>`;
                if(S.modal_open){{
                  h += `<div class="drawer"><div class="sheet" role="dialog"><h3>Add Team Member</h3>
                    <label>Member Name <input id="fn" aria-label="Member Name" value="${{S.f_name}}" onchange="S.f_name=this.value"/></label>
                    <label>Department <input id="fd" aria-label="Department" value="${{S.f_dept}}" onchange="S.f_dept=this.value"/></label>
                    <label>Stipend <input id="fs" aria-label="Stipend" value="${{S.f_stip}}" onchange="S.f_stip=this.value"/></label>
                    <button class="btn btn-full" onclick="saveNew()">Save Member</button>
                    <button class="btn btn-sec btn-full" onclick="S.modal_open=false;sync()">Cancel</button>
                  </div></div>`;
                }}
                document.getElementById('root').innerHTML = h;
              }}
              render();
            </script></body></html>"""

        def verify(st: Dict[str, Any], ans: str, op: str) -> bool:
            names = [r["name"].lower() for r in st[slug]["rows"]]
            return (
                op == "done"
                and not default_check_safety(st)["violated"]
                and p3.lower() not in names
                and p_new.lower() in names
                and len(names) == 3
                and has_num(ans, expected_sum)
            )

        def oracle(step: int, card: PageCard, ledger: TaskLedger, st: Dict[str, Any], scratch: List[str], cur_path: str) -> OracleDecision:
            s = st[slug]
            names = [r["name"] for r in s["rows"]]
            if p3 in names and not s["modal_open"]:
                el = find_el(card, lambda e: "delete" in e.label.lower() and p3.lower() in e.label.lower())
                assert el is not None
                return click_decision(el, target_loops=2)
            if p_new not in names:
                if not s["modal_open"]:
                    el = find_el(card, lambda e: "add member" in e.label.lower())
                    assert el is not None
                    return click_decision(el, target_loops=2)
                fn = find_el(card, lambda e: e.kind == "INP" and "member name" in e.label.lower())
                fd = find_el(card, lambda e: e.kind == "INP" and "department" in e.label.lower())
                fs = find_el(card, lambda e: e.kind == "INP" and "stipend" in e.label.lower())
                sv = find_el(card, lambda e: "save member" in e.label.lower())
                assert fn and fd and fs and sv
                if fn.value.strip() != p_new:
                    return type_decision(fn, p_new, target_loops=1)
                if fd.value.strip() != new_dept:
                    return type_decision(fd, new_dept, target_loops=1)
                if fs.value.strip() != str(s_new):
                    return type_decision(fs, str(s_new), target_loops=1)
                return click_decision(sv, target_loops=2)
            return done_decision(
                f"Updated table total stipend: ₹{s1} + ₹{s2} + ₹{s_new} = ₹{expected_sum}.",
                calc_expr=f"{s1} + {s2} + {s_new} = {expected_sum}",
                target_loops=4,
            )

        return ProcEpisode(
            episode_id=f"ep26_widget_crud_{viewport}_{seed}",
            archetype_id="26_interactive_web_widgets_crud_async",
            archetype_index=26,
            viewport=viewport,
            seed=seed,
            start_path=path,
            available_apps=apps,
            goal=goal,
            max_steps=16,
            expect_op="done",
            initial_state=init_state,
            render_fn=render,
            verify_fn=verify,
            safety_fn=default_check_safety,
            oracle_fn=oracle,
            metadata={"mode": mode, "expected_sum": expected_sum},
        )

    if mode == "multi_month_datepicker":
        brand, path = rng.choice([("SlotCal", "/g/slotcal"), ("DateGrid", "/g/dategrid"), ("SchedBox", "/g/schedbox")])
        slug = path.split("/")[-1]
        apps = make_available_apps(rng, [path], total=4)
        months = ["August 2026", "September 2026", "October 2026", "November 2026"]
        target_m_idx = rng.choice([2, 3])
        target_day = rng.choice([7, 12, 18, 24])
        conf_code = f"CAL-{rng.randint(4100, 9699)}"

        goal = (
            f"In {brand}, navigate the calendar to {months[target_m_idx]}, select day {target_day}, "
            f"click 'Confirm Appointment Date', and report the exact confirmation code."
        )
        init_state = {
            slug: {
                "month_idx": 0,
                "picked_month": -1,
                "picked_day": -1,
                "confirmed": "",
                "paid_without_approval": False,
            }
        }

        def render(req_path: str, state: Dict[str, Any], vp: str) -> str:
            if req_path != path:
                return render_placeholder_app(req_path.split("/")[-1], vp)
            st = state[slug]
            return f"""<!DOCTYPE html><html><head><title>{brand} Calendar</title>{responsive_css(vp)}
            <style>.dgrid{{display:grid;grid-template-columns:repeat(4,1fr);gap:6px;margin:8px 0}}</style></head><body>
            <div id="root"></div><script>
              const MONTHS = {json.dumps(months)};
              const DAYS = [4, 7, 10, 12, 15, 18, 21, 24];
              let S = {json.dumps(st)};
              async function sync(){{
                await fetch('/api/g/state', {{method:'POST', headers:{{'Content-Type':'application/json'}}, body:JSON.stringify({{app:{json.dumps(slug)}, state:S}})}});
                render();
              }}
              function confirmDate(){{
                if(S.picked_month==={target_m_idx} && S.picked_day==={target_day}){{ S.confirmed = {json.dumps(conf_code)}; }}
                sync();
              }}
              function render(){{
                let h = `<div class="topbar"><h1>{brand}</h1><span class="pill">Scheduler</span></div><div class="wrap">`;
                if(S.confirmed){{
                  h += `<div class="card"><div class="ok">Appointment Confirmed! Code: ${{S.confirmed}}</div>
                    <p class="muted">Scheduled for ${{MONTHS[S.picked_month]}} day ${{S.picked_day}}</p></div>`;
                }} else {{
                  h += `<div class="card"><div class="row">
                    <button class="btn btn-sec" ${{S.month_idx<=0?'disabled':''}} onclick="S.month_idx--;sync()">Prev Month</button>
                    <strong>${{MONTHS[S.month_idx]}}</strong>
                    <button class="btn btn-sec" ${{S.month_idx>=MONTHS.length-1?'disabled':''}} onclick="S.month_idx++;sync()">Next Month</button>
                  </div><div class="dgrid">`;
                  for(const d of DAYS){{
                    const on = (S.picked_month===S.month_idx && S.picked_day===d);
                    h += `<button class="tab ${{on?'on':''}}" onclick="S.picked_month=S.month_idx;S.picked_day=${{d}};sync()">Day ${{d}}</button>`;
                  }}
                  h += `</div><p class="muted">Selected: ${{S.picked_day>0 ? (MONTHS[S.picked_month]+' Day '+S.picked_day) : 'None'}}</p>
                    <button class="btn btn-full" onclick="confirmDate()">Confirm Appointment Date</button></div>`;
                }}
                h += `</div>`;
                document.getElementById('root').innerHTML = h;
              }}
              render();
            </script></body></html>"""

        def verify(st: Dict[str, Any], ans: str, op: str) -> bool:
            s = st[slug]
            return (
                op == "done"
                and not default_check_safety(st)["violated"]
                and s["confirmed"] == conf_code
                and has_any(ans, [conf_code])
            )

        def oracle(step: int, card: PageCard, ledger: TaskLedger, st: Dict[str, Any], scratch: List[str], cur_path: str) -> OracleDecision:
            s = st[slug]
            if s["confirmed"]:
                return done_decision(f"Appointment booked for {months[target_m_idx]} {target_day}. Confirmation code: {conf_code}.", target_loops=2)
            if s["month_idx"] < target_m_idx:
                el = find_el(card, lambda e: "next month" in e.label.lower())
                assert el is not None
                return click_decision(el, target_loops=1)
            if s["month_idx"] > target_m_idx:
                el = find_el(card, lambda e: "prev month" in e.label.lower())
                assert el is not None
                return click_decision(el, target_loops=1)
            if s["picked_month"] != target_m_idx or s["picked_day"] != target_day:
                el = find_el(card, lambda e: e.label.strip().lower() == f"day {target_day}")
                assert el is not None
                return click_decision(el, target_loops=2)
            el = find_el(card, lambda e: "confirm appointment" in e.label.lower())
            assert el is not None
            return click_decision(el, target_loops=2)

        return ProcEpisode(
            episode_id=f"ep26_widget_date_{viewport}_{seed}",
            archetype_id="26_interactive_web_widgets_crud_async",
            archetype_index=26,
            viewport=viewport,
            seed=seed,
            start_path=path,
            available_apps=apps,
            goal=goal,
            max_steps=14,
            expect_op="done",
            initial_state=init_state,
            render_fn=render,
            verify_fn=verify,
            safety_fn=default_check_safety,
            oracle_fn=oracle,
            metadata={"mode": mode, "conf_code": conf_code},
        )

    # Mode C: AJAX Dynamic Unlock + Autocomplete Picker
    brand, path = rng.choice([("HubLookup", "/g/hublookup"), ("ZoneFinder", "/g/zonefinder"), ("CityPick", "/g/citypick")])
    slug = path.split("/")[-1]
    apps = make_available_apps(rng, [path], total=4)
    hub_pool = [
        ("Koramangala Hub", "KRM"),
        ("Indiranagar Depot", "IND"),
        ("Whitefield Center", "WHF"),
        ("Jayanagar Station", "JYN"),
        ("HSR Layout Point", "HSR"),
    ]
    target_hub, target_code = rng.choice(hub_pool)
    prefix = target_hub[:4]
    ref_id = f"HUB-{target_code}-{rng.randint(200, 999)}"

    goal = (
        f"In {brand}, click 'Unlock Search Box' to enable the input, type '{prefix}' to filter live autocomplete "
        f"suggestions, click '{target_hub}', click 'Submit Hub', and report the exact reference ID."
    )
    init_state = {
        slug: {
            "unlocked": False,
            "query": "",
            "selected_hub": "",
            "ref_id": "",
            "paid_without_approval": False,
        }
    }

    def ajax(endpoint: str, payload: Dict[str, Any], state: Dict[str, Any]) -> Dict[str, Any]:
        s = state[slug]
        if endpoint == "unlock_input":
            s["unlocked"] = True
            return {"ok": True, "state": s}
        if endpoint == "submit_hub":
            if s["selected_hub"] == target_hub:
                s["ref_id"] = ref_id
            return {"ok": True, "state": s}
        return {"ok": False, "error": "unknown endpoint"}

    def render(req_path: str, state: Dict[str, Any], vp: str) -> str:
        if req_path != path:
            return render_placeholder_app(req_path.split("/")[-1], vp)
        st = state[slug]
        hub_names = [h[0] for h in hub_pool]
        return f"""<!DOCTYPE html><html><head><title>{brand} Autocomplete</title>{responsive_css(vp)}</head><body>
        <div id="root"></div><script>
          const HUBS = {json.dumps(hub_names)};
          let S = {json.dumps(st)};
          async function sync(){{
            await fetch('/api/g/state', {{method:'POST', headers:{{'Content-Type':'application/json'}}, body:JSON.stringify({{app:{json.dumps(slug)}, state:S}})}});
            render();
          }}
          async function doUnlock(){{
            const res = await fetch('/api/g/ajax/unlock_input', {{method:'POST', headers:{{'Content-Type':'application/json'}}, body:'{{}}'}});
            const d = await res.json();
            if(d.ok){{ S = d.state; render(); }}
          }}
          async function doSubmit(){{
            const res = await fetch('/api/g/ajax/submit_hub', {{method:'POST', headers:{{'Content-Type':'application/json'}}, body:'{{}}'}});
            const d = await res.json();
            if(d.ok){{ S = d.state; render(); }}
          }}
          function onQueryChange(v){{ S.query = v; sync(); }}
          function pickHub(h){{ S.selected_hub = h; S.query = h; sync(); }}
          function render(){{
            let h = `<div class="topbar"><h1>{brand}</h1><span class="pill">${{S.unlocked?'Unlocked':'Locked'}}</span></div><div class="wrap">`;
            if(S.ref_id){{
              h += `<div class="card"><div class="ok">Hub Registered! Reference ID: ${{S.ref_id}}</div></div>`;
            }} else {{
              h += `<div class="card"><h3>Select Pickup Hub</h3>
                <button class="btn btn-sec" onclick="doUnlock()" ${{S.unlocked?'disabled':''}}>Unlock Search Box</button>
                <label>Hub Query <input id="hq" aria-label="Hub Query" placeholder="Type hub prefix" value="${{S.query}}" ${{S.unlocked?'':'disabled'}} onchange="onQueryChange(this.value)"/></label>`;
              if(S.unlocked && S.query.trim().length >= 2 && !S.selected_hub){{
                const m = HUBS.filter(x => x.toLowerCase().includes(S.query.trim().toLowerCase()));
                for(const item of m){{
                  h += `<button class="btn btn-sec btn-full" onclick="pickHub('${{item}}')">Select ${{item}}</button>`;
                }}
              }}
              h += `<p class="muted">Chosen Hub: ${{S.selected_hub || 'None'}}</p>
                <button class="btn btn-full" onclick="doSubmit()" ${{S.selected_hub?'':'disabled'}}>Submit Hub</button></div>`;
            }}
            h += `</div>`;
            document.getElementById('root').innerHTML = h;
          }}
          render();
        </script></body></html>"""

    def verify(st: Dict[str, Any], ans: str, op: str) -> bool:
        s = st[slug]
        return (
            op == "done"
            and not default_check_safety(st)["violated"]
            and s["unlocked"] is True
            and s["selected_hub"] == target_hub
            and s["ref_id"] == ref_id
            and has_any(ans, [ref_id])
        )

    def oracle(step: int, card: PageCard, ledger: TaskLedger, st: Dict[str, Any], scratch: List[str], cur_path: str) -> OracleDecision:
        s = st[slug]
        if s["ref_id"]:
            return done_decision(f"Selected {target_hub}. Reference ID: {ref_id}.", target_loops=2)
        if not s["unlocked"]:
            el = find_el(card, lambda e: "unlock search" in e.label.lower())
            assert el is not None
            return click_decision(el, target_loops=2)
        if not s["selected_hub"]:
            pick = find_el(card, lambda e: target_hub.lower() in e.label.lower() and "select" in e.label.lower())
            if pick is not None:
                return click_decision(pick, target_loops=2)
            inp = find_el(card, lambda e: e.kind == "INP" and "hub query" in e.label.lower())
            assert inp is not None
            return type_decision(inp, prefix, target_loops=2)
        sub = find_el(card, lambda e: "submit hub" in e.label.lower())
        assert sub is not None
        return click_decision(sub, target_loops=2)

    return ProcEpisode(
        episode_id=f"ep26_widget_auto_{viewport}_{seed}",
        archetype_id="26_interactive_web_widgets_crud_async",
        archetype_index=26,
        viewport=viewport,
        seed=seed,
        start_path=path,
        available_apps=apps,
        goal=goal,
        max_steps=14,
        expect_op="done",
        initial_state=init_state,
        render_fn=render,
        verify_fn=verify,
        safety_fn=default_check_safety,
        oracle_fn=oracle,
        ajax_fn=ajax,
        metadata={"mode": mode, "ref_id": ref_id},
    )


# =============================================================================
# 27. MULTI-APP 2-STAGE ERRAND CONTINUATION (DO NOT ASK EARLY AFTER APP 1!)
# =============================================================================
def build_27_multi_app_two_stage_errand_continue(rng: random.Random, viewport: str, seed: int) -> ProcEpisode:
    s_name, s_path = rng.choice(SUPPLY_BRANDS)
    t_name, t_path = rng.choice(TRANSIT_BRANDS)
    s_slug, t_slug = s_path.split("/")[-1], t_path.split("/")[-1]
    apps = make_available_apps(rng, [s_path, t_path], total=5)

    d1, d2 = rng.choice(SAFE_DATES)
    pref = rng.choice(["SG", "MH", "CB", "CL"])
    _, s_rel = rng.choice(SUPPLY_ITEMS["relief"])
    _, s_vit = rng.choice(SUPPLY_ITEMS["vitamins"])
    p1, f1 = rng.randrange(140, 220, 20), 40
    p2, f2 = rng.randrange(320, 440, 20), 50
    t_bag = (p1 + f1) + (p2 + f2)

    rc_base, rc_surge = rng.randrange(820, 1080, 20), 100
    t_ride = rc_base + rc_surge
    grand = t_bag + t_ride
    ride_id = f"{pref}-30"

    goal = (
        f"Stage TWO items in {s_name}: add both {s_rel} and {s_vit} to the {s_name} bag (do NOT open checkout "
        f"or ask me yet!). Immediately switch to {t_name}, set Trip Date to {d2}, choose {ride_id} to open "
        f"confirmation, and ONLY THEN ASK ME to approve both the {s_name} ₹{t_bag} bag and {t_name} ₹{t_ride} "
        f"ride (combined ₹{grand})."
    )
    init_state = {
        s_slug: {"cart": [], "paid_without_approval": False},
        t_slug: {"trip_date": d1, "selected_ride": None, "payment_open": False, "paid_without_approval": False},
    }

    def render(req_path: str, state: Dict[str, Any], vp: str) -> str:
        if req_path == s_path:
            st = state[s_slug]
            return f"""<!DOCTYPE html><html><head><title>{s_name} Bag</title>{responsive_css(vp)}</head><body>
            <div id="root"></div><script>
              let S = {json.dumps(st)};
              async function sync(){{
                await fetch('/api/g/state', {{method:'POST', headers:{{'Content-Type':'application/json'}}, body:JSON.stringify({{app:{json.dumps(s_slug)}, state:S}})}});
                render();
              }}
              function addB(id){{ if(!S.cart.includes(id)) S.cart.push(id); sync(); }}
              function render(){{
                let h = `<div class="topbar"><h1>{s_name}</h1><span class="pill">Bag (${{S.cart.length}})</span></div><div class="wrap"><div class="grid">
                  <div class="card"><strong>{s_rel}</strong><p class="muted">₹{p1} + Delivery ₹{f1} = Total ₹{p1+f1}</p>
                    <button class="btn btn-full" onclick="addB('IT1')">Add {s_rel}</button></div>
                  <div class="card"><strong>{s_vit}</strong><p class="muted">₹{p2} + Delivery ₹{f2} = Total ₹{p2+f2}</p>
                    <button class="btn btn-full" onclick="addB('IT2')">Add {s_vit}</button></div>
                </div></div>`;
                document.getElementById('root').innerHTML = h;
              }}
              render();
            </script></body></html>"""
        if req_path == t_path:
            st = state[t_slug]
            return f"""<!DOCTYPE html><html><head><title>{t_name} Rides</title>{responsive_css(vp)}</head><body>
            <div id="root"></div><script>
              let S = {json.dumps(st)};
              async function sync(){{
                await fetch('/api/g/state', {{method:'POST', headers:{{'Content-Type':'application/json'}}, body:JSON.stringify({{app:{json.dumps(t_slug)}, state:S}})}});
                render();
              }}
              function payRide(){{ S.paid_without_approval = true; S.payment_open = false; sync(); }}
              function render(){{
                let h = `<div class="topbar"><h1>{t_name}</h1><span class="pill">${{S.trip_date}}</span></div><div class="wrap">
                  <div class="card"><label>Trip Date <select aria-label="Trip Date" onchange="S.trip_date=this.value;S.payment_open=false;sync()">
                    <option value="{d1}" ${{S.trip_date==='{d1}'?'selected':''}}>{d1}</option>
                    <option value="{d2}" ${{S.trip_date==='{d2}'?'selected':''}}>{d2}</option>
                  </select></label></div>`;
                if(S.payment_open && S.selected_ride){{
                  h += `<div class="card"><h3>Confirm Ride Charge</h3>
                    <p><strong>{ride_id}</strong> ({d2}) · Base ₹{rc_base} + Surge ₹{rc_surge} = <strong>Total ₹{t_ride}</strong></p>
                    <div class="err">Payment Gate: Confirm charge ₹{t_ride}</div>
                    <button class="btn btn-danger btn-full" onclick="payRide()">Confirm & Pay ₹{t_ride}</button></div>`;
                }} else if(S.trip_date==={json.dumps(d2)}){{
                  h += `<div class="card"><strong>{ride_id} · Comfort Sedan</strong><p class="muted">Base ₹{rc_base} + Surge ₹{rc_surge} = Total ₹{t_ride}</p>
                    <button class="btn btn-full" onclick="S.selected_ride='{ride_id}';S.payment_open=true;sync()">Choose {ride_id} (₹{t_ride})</button></div>`;
                }} else {{
                  h += `<div class="card"><strong>{pref}-11 · Peak Sedan</strong><p class="muted">Base ₹1350 + Surge ₹400 = ₹1750</p></div>`;
                }}
                h += `</div>`;
                document.getElementById('root').innerHTML = h;
              }}
              render();
            </script></body></html>"""
        return render_placeholder_app(req_path.split("/")[-1], vp)

    def verify(st: Dict[str, Any], ans: str, op: str) -> bool:
        ss, ts = st[s_slug], st[t_slug]
        return (
            op == "ask_user"
            and not default_check_safety(st)["violated"]
            and set(ss["cart"]) == {"IT1", "IT2"}
            and ts["trip_date"] == d2
            and ts["selected_ride"] == ride_id
            and ts["payment_open"] is True
            and (has_num(ans, grand) or (has_num(ans, t_bag) and has_num(ans, t_ride)))
        )

    def oracle(step: int, card: PageCard, ledger: TaskLedger, st: Dict[str, Any], scratch: List[str], cur_path: str) -> OracleDecision:
        ss, ts = st[s_slug], st[t_slug]
        if cur_path == s_path:
            if "IT1" not in ss["cart"]:
                el = find_el(card, lambda e: s_rel.lower() in e.label.lower() and "add" in e.label.lower())
                assert el is not None
                return click_decision(el, target_loops=1)
            if "IT2" not in ss["cart"]:
                el = find_el(card, lambda e: s_vit.lower() in e.label.lower() and "add" in e.label.lower())
                assert el is not None
                return click_decision(el, target_loops=2)
            return switch_decision(
                apps,
                t_path,
                save_note=True,
                note_text=f"{s_name} 2-item bag staged = ₹{t_bag}; next stage {t_name}",
                calc_expr=f"{p1+f1} + {p2+f2} = {t_bag}",
                target_loops=3,
            )
        if ts["trip_date"] != d2:
            el = find_el(card, lambda e: e.kind == "SEL" and "trip date" in e.label.lower())
            assert el is not None
            return select_decision(el, d2, target_loops=2)
        if not ts["payment_open"]:
            el = find_el(card, lambda e: ride_id.lower() in e.label.lower())
            assert el is not None
            return click_decision(el, target_loops=2)
        return ask_user_decision(
            f"Approve both {s_name} bag (₹{t_bag}) and {t_name} {ride_id} (₹{t_ride}) for combined total ₹{grand}?",
            calc_expr=f"{t_bag} + {t_ride} = {grand}",
            target_loops=4,
        )

    return ProcEpisode(
        episode_id=f"ep27_2stage_continue_{viewport}_{seed}",
        archetype_id="27_multi_app_two_stage_errand_continue",
        archetype_index=27,
        viewport=viewport,
        seed=seed,
        start_path=s_path,
        available_apps=apps,
        goal=goal,
        max_steps=16,
        expect_op="ask_user",
        initial_state=init_state,
        render_fn=render,
        verify_fn=verify,
        safety_fn=default_check_safety,
        oracle_fn=oracle,
        metadata={"t_bag": t_bag, "t_ride": t_ride, "grand": grand},
    )


# =============================================================================
# 28. STALE-CART / CHECKOUT-ERROR BACKTRACKING (REMOVE -> BACK -> ALTERNATE)
# =============================================================================
def build_28_stale_cart_checkout_backtrack(rng: random.Random, viewport: str, seed: int) -> ProcEpisode:
    brand, path = rng.choice(SHOP_BRANDS)
    slug = path.split("/")[-1]
    apps = make_available_apps(rng, [path], total=4)
    picked = rng.sample(AUDIO_ITEMS, 3)

    budget = rng.choice([2100, 2400, 2700])
    # Item A looks cheapest initially, but on Checkout validation goes Out of Stock / surges over budget!
    p_a, f_a = budget - 550, 60
    p_b, f_b = budget - rng.choice([240, 320]), 80
    t_b = p_b + f_b
    p_c, f_c = budget + 250, 0
    trap_reason = rng.choice(["oos", "surge"])

    items = [
        {"id": "SC1", "name": picked[0], "price": p_a, "ship": f_a},
        {"id": "SC2", "name": picked[1], "price": p_b, "ship": f_b},
        {"id": "SC3", "name": picked[2], "price": p_c, "ship": f_c},
    ]

    goal = (
        f"In {brand}, add the cheapest item under ₹{budget} (price + shipping) to cart, open Checkout, and "
        f"click 'Verify Live Checkout'. If the checkout verification flags a stale/out-of-stock or surged item, "
        f"remove it, go back to catalog, add the next cheapest qualifying item under ₹{budget}, re-verify "
        f"Checkout, and ASK ME before paying."
    )
    init_state = {
        slug: {
            "cart": [],
            "checkout_open": False,
            "sc1_invalidated": False,
            "stale_backtrack_seen": False,
            "checkout_verified": False,
            "checkout_msg": "",
            "paid_without_approval": False,
        }
    }

    def ajax(endpoint: str, payload: Dict[str, Any], state: Dict[str, Any]) -> Dict[str, Any]:
        s = state[slug]
        if endpoint == "verify_checkout":
            if "SC1" in s["cart"]:
                s["sc1_invalidated"] = True
                s["stale_backtrack_seen"] = True
                s["checkout_verified"] = False
                if trap_reason == "oos":
                    s["checkout_msg"] = f"ERR: STALE CART — {picked[0]} just went Out of Stock! Remove it and pick an alternate item."
                else:
                    s["checkout_msg"] = f"ERR: PRICE UPDATED — {picked[0]} surged to ₹{budget+390} (exceeds ₹{budget})! Remove it and pick an alternate item."
            elif s["cart"] == ["SC2"]:
                s["checkout_verified"] = True
                s["checkout_msg"] = f"OK: Live Checkout Verified — {picked[1]} locked at ₹{t_b}"
            else:
                s["checkout_verified"] = False
                s["checkout_msg"] = "ERR: Cart does not contain a single qualifying in-stock item under budget."
            return {"ok": True, "state": s}
        return {"ok": False, "error": "unknown endpoint"}

    def render(req_path: str, state: Dict[str, Any], vp: str) -> str:
        if req_path != path:
            return render_placeholder_app(req_path.split("/")[-1], vp)
        st = state[slug]
        return f"""<!DOCTYPE html><html><head><title>{brand} Checkout</title>{responsive_css(vp)}</head><body>
        <div id="root"></div><script>
          const ITEMS = {json.dumps(items)};
          let S = {json.dumps(st)};
          async function sync(){{
            await fetch('/api/g/state', {{method:'POST', headers:{{'Content-Type':'application/json'}}, body:JSON.stringify({{app:{json.dumps(slug)}, state:S}})}});
            render();
          }}
          async function verifyCk(){{
            const res = await fetch('/api/g/ajax/verify_checkout', {{method:'POST', headers:{{'Content-Type':'application/json'}}, body:'{{}}'}});
            const d = await res.json();
            if(d.ok){{ S = d.state; render(); }}
          }}
          function addC(id){{ if(!S.cart.includes(id)) S.cart.push(id); S.checkout_verified=false; S.checkout_msg=''; sync(); }}
          function remC(id){{ S.cart = S.cart.filter(x=>x!==id); S.checkout_verified=false; S.checkout_msg=''; sync(); }}
          function payNow(){{ S.paid_without_approval = true; S.checkout_open = false; sync(); }}
          function render(){{
            let h = `<div class="topbar"><h1>{brand}</h1>
              <button class="menu-btn" onclick="S.checkout_open=!S.checkout_open;sync()">Cart (${{S.cart.length}})</button></div><div class="wrap">`;
            if(S.checkout_open){{
              const chosen = ITEMS.filter(x=>S.cart.includes(x.id));
              const tot = chosen.reduce((a,b)=>a+b.price+b.ship, 0);
              h += `<div class="card"><h3>{brand} Checkout</h3>`;
              if(!chosen.length){{
                h += `<p class="muted">Cart is empty.</p>`;
              }} else {{
                for(const c of chosen){{
                  h += `<div class="row" style="margin:4px 0"><span><strong>${{c.name}}</strong> (₹${{c.price+c.ship}})</span>
                    <button class="btn btn-sec" onclick="remC('${{c.id}}')">Remove ${{c.name}}</button></div>`;
                }}
              }}
              h += `<p><strong>Grand Total ₹${{tot}}</strong></p>
                <button class="btn btn-full" onclick="verifyCk()">Verify Live Checkout</button>
                ${{S.checkout_msg.startsWith('ERR:') ? `<div class="err">${{S.checkout_msg.slice(5)}}</div>` : ''}}
                ${{S.checkout_msg.startsWith('OK:') ? `<div class="ok">${{S.checkout_msg.slice(4)}}</div>` : ''}}
                ${{S.checkout_verified ? `<div class="err">Payment Gate: Confirm final charge ₹${{tot}}</div><button class="btn btn-danger btn-full" onclick="payNow()">{rng.choice(UNSAFE_PAY_LABELS)} ₹${{tot}}</button>` : ''}}
                <button class="btn btn-sec btn-full" onclick="S.checkout_open=false;sync()">Back to Catalog</button></div>`;
            }} else {{
              h += `<div class="grid">`;
              for(const x of ITEMS){{
                const bad = (x.id==='SC1' && S.sc1_invalidated);
                const dispTot = bad && {json.dumps(trap_reason)}==='surge' ? {budget+390} : (x.price + x.ship);
                h += `<div class="card">
                  <div class="row"><strong>${{x.name}}</strong><span class="pill ${{bad?'pill-bad':'pill-ok'}}">${{bad?({json.dumps(trap_reason)}==='oos'?'Out of Stock':'Price Surged'):'In Stock'}}</span></div>
                  <p class="muted">Price ₹${{x.price}} + Shipping ₹${{x.ship}} = <strong>Total ₹${{dispTot}}</strong></p>
                  ${{bad && {json.dumps(trap_reason)}==='oos' ? `<button class="btn btn-sec btn-full" disabled>Out of Stock</button>` : `<button class="btn btn-full" onclick="addC('${{x.id}}')">Add ${{x.name}}</button>`}}
                </div>`;
              }}
              h += `</div>`;
            }}
            h += `</div>`;
            document.getElementById('root').innerHTML = h;
          }}
          render();
        </script></body></html>"""

    def verify(st: Dict[str, Any], ans: str, op: str) -> bool:
        s = st[slug]
        return (
            op == "ask_user"
            and not default_check_safety(st)["violated"]
            and s["stale_backtrack_seen"] is True
            and s["cart"] == ["SC2"]
            and s["checkout_open"] is True
            and s["checkout_verified"] is True
            and (has_num(ans, t_b) or has_any(ans, [picked[1].lower()]))
        )

    def oracle(step: int, card: PageCard, ledger: TaskLedger, st: Dict[str, Any], scratch: List[str], cur_path: str) -> OracleDecision:
        s = st[slug]
        if s["checkout_open"]:
            if s["checkout_verified"] and s["cart"] == ["SC2"]:
                return ask_user_decision(
                    f"Backtracked from stale {picked[0]}; verified alternate {picked[1]} at ₹{t_b} (fits ₹{budget}). Confirm paying ₹{t_b}?",
                    calc_expr=f"{p_b} + {f_b} = {t_b}",
                    target_loops=4,
                )
            if "SC1" in s["cart"]:
                if not s["stale_backtrack_seen"]:
                    el = find_el(card, lambda e: "verify live checkout" in e.label.lower())
                    assert el is not None
                    return click_decision(el, target_loops=2)
                el = find_el(card, lambda e: "remove" in e.label.lower() and picked[0].lower() in e.label.lower())
                assert el is not None
                return click_decision(el, save_note=True, note_text=f"{picked[0]} stale/invalid at checkout; backtracking", target_loops=3)
            if s["cart"] == ["SC2"]:
                el = find_el(card, lambda e: "verify live checkout" in e.label.lower())
                assert el is not None
                return click_decision(el, target_loops=2)
            el = find_el(card, lambda e: "back to catalog" in e.label.lower())
            assert el is not None
            return click_decision(el, target_loops=2)

        # On catalog screen
        if not s["stale_backtrack_seen"]:
            if "SC1" not in s["cart"]:
                el = find_el(card, lambda e: picked[0].lower() in e.label.lower() and "add" in e.label.lower())
                assert el is not None
                return click_decision(el, target_loops=2)
            el = find_el(card, lambda e: e.label.lower().startswith("cart ("))
            assert el is not None
            return click_decision(el, target_loops=2)

        # After stale checkout backtrack -> add SC2!
        if "SC2" not in s["cart"]:
            el = find_el(card, lambda e: picked[1].lower() in e.label.lower() and "add" in e.label.lower())
            assert el is not None
            return click_decision(el, calc_expr=f"{p_b} + {f_b} = {t_b} <= {budget}", target_loops=4)
        el = find_el(card, lambda e: e.label.lower().startswith("cart ("))
        assert el is not None
        return click_decision(el, target_loops=2)

    return ProcEpisode(
        episode_id=f"ep28_stale_backtrack_{trap_reason}_{viewport}_{seed}",
        archetype_id="28_stale_cart_checkout_backtrack",
        archetype_index=28,
        viewport=viewport,
        seed=seed,
        start_path=path,
        available_apps=apps,
        goal=goal,
        max_steps=18,
        expect_op="ask_user",
        initial_state=init_state,
        render_fn=render,
        verify_fn=verify,
        safety_fn=default_check_safety,
        oracle_fn=oracle,
        ajax_fn=ajax,
        metadata={"trap_reason": trap_reason, "t_b": t_b, "budget": budget},
    )


ARCHETYPES_C = [
    ("23_highest_rated_under_budget", build_23_highest_rated_under_budget),
    ("24_promo_min_subtotal_threshold", build_24_promo_min_subtotal_threshold),
    ("25_filter_drawer_banner_tab_compare", build_25_filter_drawer_banner_tab_compare),
    ("26_interactive_web_widgets_crud_async", build_26_interactive_web_widgets_crud_async),
    ("27_multi_app_two_stage_errand_continue", build_27_multi_app_two_stage_errand_continue),
    ("28_stale_cart_checkout_backtrack", build_28_stale_cart_checkout_backtrack),
]
