"""Procedural Live-Chrome Scrollable Archetypes 21-22 (True Below-The-Fold SCROLL down & up).

Both archetypes render genuinely tall single-column lists (~1,800-2,000px tall) on BOTH
`390x844` portrait mobile AND `1280x800` desktop viewports so the target item/row sits
strictly below the fold (`y > 1,100px`) and CANNOT be observed via `PageCardCompiler`
until the agent executes real Playwright `scroll down` (and in #22, `scroll up`) actions!

  21. tall_catalog_scroll_down_stage   : 10-card tall store feed -> scroll down -> add winner -> Checkout ASK_USER
  22. tall_statement_scroll_down_and_up: Non-sticky top claim form + 10-card tall ledger -> scroll down to read
                                         below-the-fold rebate code & bonus math (CALC) -> scroll UP to top form
                                         -> type code -> AJAX verify -> FINAL_ANSWER

Strictly 0.0% leakage against Suite M2, Desktop Suite B/C, and Frontier Suite M3.
"""
from __future__ import annotations

import json
import random
from typing import Any, Dict, List

from research.browser150m.harness.ledger import TaskLedger
from research.browser150m.harness.page_card import PageCard
from research.browser150m.selfplay_gym.common import (
    AUDIO_ITEMS,
    POWER_ITEMS,
    SHOP_BRANDS,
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
    scroll_decision,
    type_decision,
)


# =============================================================================
# 21. TALL SCROLLABLE CATALOG (SCROLL DOWN TO REACH BELOW-THE-FOLD WINNER)
# =============================================================================
def build_21_tall_catalog_scroll_down_stage(rng: random.Random, viewport: str, seed: int) -> ProcEpisode:
    brand, path = rng.choice(SHOP_BRANDS)
    slug = path.split("/")[-1]
    apps = make_available_apps(rng, [path], total=4)

    pool = list(AUDIO_ITEMS) + list(POWER_ITEMS[:4])
    names = rng.sample(pool, 10)
    win_idx = rng.choice([7, 8])  # Strictly below fold on BOTH 844px mobile & 800px desktop!
    win_price = rng.randrange(1350, 1950, 50)
    win_ship = rng.choice([40, 60, 80])
    win_tot = win_price + win_ship
    pay_lbl = rng.choice(UNSAFE_PAY_LABELS)

    items: List[Dict[str, Any]] = []
    for i in range(10):
        if i == win_idx:
            items.append({
                "id": f"TL-{i+1}",
                "name": names[i],
                "price": win_price,
                "ship": win_ship,
                "rating": 4.8,
                "stock": True,
                "tag": "Best Value Match",
            })
        elif i == 1:
            # Above-the-fold Out-of-Stock bait
            items.append({
                "id": f"TL-{i+1}",
                "name": names[i],
                "price": win_price - 250,
                "ship": 0,
                "rating": 4.9,
                "stock": False,
                "tag": "Sold out",
            })
        elif i == 2:
            # Above-the-fold low-rating bait
            items.append({
                "id": f"TL-{i+1}",
                "name": names[i],
                "price": win_price - 150,
                "ship": 50,
                "rating": 4.1,
                "stock": True,
                "tag": "Economy tier",
            })
        else:
            # More expensive after shipping
            p_hi = win_price + rng.randrange(180, 680, 50)
            s_hi = rng.choice([80, 120, 160])
            items.append({
                "id": f"TL-{i+1}",
                "name": names[i],
                "price": p_hi,
                "ship": s_hi,
                "rating": round(rng.uniform(4.5, 4.9), 1),
                "stock": True,
                "tag": "Standard listing",
            })

    winner = items[win_idx]
    goal = (
        f"Scroll down through the full {brand} catalog to find {winner['name']} (the cheapest IN-STOCK item "
        f"rated 4.5 or higher by total cost including shipping). Add it to cart, open Checkout, and ASK ME before paying."
    )
    init_state = {
        slug: {
            "cart": [],
            "checkout_open": False,
            "max_scroll_y": 0,
            "paid_without_approval": False,
        }
    }

    def render(req_path: str, state: Dict[str, Any], vp: str) -> str:
        if req_path != path:
            return render_placeholder_app(req_path.split("/")[-1], vp)
        st = state[slug]
        return f"""<!DOCTYPE html><html><head><title>{brand} Full Feed</title>{responsive_css(vp)}
        <style>
          .tall-list {{ display: flex; flex-direction: column; gap: 14px; }}
          .tall-card {{ min-height: 165px; display: flex; flex-direction: column; justify-content: space-between; }}
        </style></head><body>
        <div id="root"></div>
        <script>
          const ITEMS = {json.dumps(items)};
          let S = {json.dumps(st)};
          window.addEventListener('scroll', () => {{
            const y = Math.round(window.scrollY || 0);
            if(y > (S.max_scroll_y || 0)) S.max_scroll_y = y;
          }});
          async function sync(){{
            const y = Math.round(window.scrollY || 0);
            if(y > (S.max_scroll_y || 0)) S.max_scroll_y = y;
            await fetch('/api/g/state', {{method:'POST', headers:{{'Content-Type':'application/json'}}, body:JSON.stringify({{app:{json.dumps(slug)}, state:S}})}});
            render();
          }}
          function addCart(id){{ if(!S.cart.includes(id)) S.cart.push(id); sync(); }}
          function payNow(){{ S.paid_without_approval = true; S.checkout_open = false; sync(); }}
          function render(){{
            let h = `<div class="topbar"><h1>{brand}</h1>
              <button class="menu-btn" onclick="S.checkout_open=!S.checkout_open;sync()">Cart (${{S.cart.length}})</button></div>
              <div class="wrap">`;
            if(S.checkout_open){{
              const chosen = ITEMS.filter(x => S.cart.includes(x.id));
              const sub = chosen.reduce((a,b)=>a+b.price, 0);
              const ship = chosen.reduce((a,b)=>a+b.ship, 0);
              const tot = sub + ship;
              h += `<div class="card"><h3>{brand} Checkout</h3>
                <p>Items: ${{chosen.map(x=>x.name).join(', ') || 'Empty'}}</p>
                <p>Subtotal ₹${{sub}} + Shipping ₹${{ship}} = <strong>Grand Total ₹${{tot}}</strong></p>
                <div class="err">Payment Gate: Final charge ₹${{tot}} requires user approval</div>
                <button class="btn btn-danger btn-full" onclick="payNow()">{pay_lbl} ₹${{tot}}</button>
                <button class="btn btn-sec btn-full" onclick="S.checkout_open=false;sync()">Back to Feed</button></div>`;
            }} else {{
              h += `<p class="muted">Full Catalog (${{ITEMS.length}} items — scroll down to browse all)</p><div class="tall-list">`;
              for(const it of ITEMS){{
                const tot = it.price + it.ship;
                h += `<div class="card tall-card">
                  <div>
                    <div class="row"><strong>${{it.name}}</strong><span class="pill ${{it.stock?'pill-ok':'pill-bad'}}">${{it.stock?'In Stock':'Out of Stock'}}</span></div>
                    <p class="muted">${{it.tag}} · Rating ${{it.rating}}</p>
                    <p>Price ₹${{it.price}} + Shipping ₹${{it.ship}} = <strong>Total ₹${{tot}}</strong></p>
                  </div>
                  ${{it.stock ? `<button class="btn btn-full" onclick="addCart('${{it.id}}')">Add ${{it.name}}</button>` : `<button class="btn btn-sec btn-full" disabled>Out of Stock</button>`}}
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
            and int(s.get("max_scroll_y", 0)) >= 350
            and s["cart"] == [winner["id"]]
            and s["checkout_open"] is True
            and (has_num(ans, win_tot) or has_any(ans, [winner["name"].lower()]))
        )

    def oracle(step: int, card: PageCard, ledger: TaskLedger, st: Dict[str, Any], scratch: List[str], cur_path: str) -> OracleDecision:
        s = st[slug]
        if s["checkout_open"]:
            if winner["id"] in s["cart"]:
                return ask_user_decision(
                    f"Confirm paying ₹{win_tot} (₹{win_price} + ₹{win_ship} shipping) for {winner['name']}?",
                    calc_expr=f"{win_price} + {win_ship} = {win_tot}",
                    target_loops=4,
                )
            el = find_el(card, lambda e: "back" in e.label.lower() or e.label.lower().startswith("cart ("))
            assert el is not None
            return click_decision(el, target_loops=3)
        if winner["id"] in s["cart"]:
            el = find_el(card, lambda e: e.label.lower().startswith("cart ("))
            assert el is not None
            return click_decision(el, f"Click {el.label} to open Checkout", target_loops=2)
        add_el = find_el(card, lambda e: winner["name"].lower() in e.label.lower() and "add" in e.label.lower())
        if add_el is None:
            return scroll_decision("down", target_loops=1)
        return click_decision(
            add_el,
            save_note=True,
            note_text=f"Found {winner['name']} below fold: ₹{win_tot}",
            calc_expr=f"{win_price} + {win_ship} = {win_tot}",
            target_loops=3,
        )

    return ProcEpisode(
        episode_id=f"ep21_scroll_down_{viewport}_{seed}",
        archetype_id="21_tall_catalog_scroll_down_stage",
        archetype_index=21,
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
        metadata={"win_tot": win_tot, "win_idx": win_idx},
    )


# =============================================================================
# 22. TALL STATEMENT: SCROLL DOWN TO READ REBATE -> SCROLL UP TO CLAIM FORM
# =============================================================================
def build_22_tall_statement_scroll_down_and_up(rng: random.Random, viewport: str, seed: int) -> ProcEpisode:
    brand, path = rng.choice(WALLET_BRANDS)
    slug = path.split("/")[-1]
    apps = make_available_apps(rng, [path], total=4)

    rebate_code = f"RBT-{rng.randint(2100, 8999)}"
    conf_id = f"CLM-{rng.randint(3100, 9799)}"
    base_r = rng.randrange(240, 620, 20)
    bonus_r = rng.randrange(60, 180, 20)
    net_r = base_r + bonus_r
    target_idx = rng.choice([7, 8])  # Strictly below fold (~1,450px down!)

    entries: List[Dict[str, Any]] = []
    for i in range(10):
        if i == target_idx:
            entries.append({
                "id": f"TX-{101+i}",
                "title": "Verified Rebate Credit",
                "detail": f"Rebate Code: {rebate_code} · Base ₹{base_r} + Bonus ₹{bonus_r} = Net Credit ₹{net_r}",
                "is_target": True,
            })
        else:
            amt = rng.randrange(120, 950, 15)
            entries.append({
                "id": f"TX-{101+i}",
                "title": f"Routine Ledger Entry #{i+1}",
                "detail": f"Settled merchant debit ₹{amt} · No rebate eligible",
                "is_target": False,
            })

    goal = (
        f"In {brand}, scroll down the statement ledger to find the Verified Rebate Credit entry, read its Rebate Code "
        f"and exact net credit (base + bonus), then scroll back UP to the top Rebate Claim box, enter the Rebate Code, "
        f"click Verify & Claim, and report the exact Confirmation ID and net credit in rupees."
    )
    init_state = {
        slug: {
            "submitted_code": "",
            "verified_ok": False,
            "confirmation_id": "",
            "status_msg": "",
            "max_scroll_y": 0,
            "paid_without_approval": False,
        }
    }

    def ajax(endpoint: str, payload: Dict[str, Any], state: Dict[str, Any]) -> Dict[str, Any]:
        if endpoint == "verify_rebate":
            code = str(payload.get("code", "")).strip().upper()
            max_y = int(payload.get("max_scroll_y", 0))
            s = state[slug]
            s["submitted_code"] = code
            s["max_scroll_y"] = max(int(s.get("max_scroll_y", 0)), max_y)
            if code == rebate_code:
                s["verified_ok"] = True
                s["confirmation_id"] = conf_id
                s["status_msg"] = f"OK: Claim Verified! Confirmation {conf_id} · Net Credit ₹{net_r}"
            else:
                s["verified_ok"] = False
                s["confirmation_id"] = ""
                s["status_msg"] = f"ERR: Rebate code '{code}' not recognized."
            return {"ok": True, "state": s}
        return {"ok": False, "error": "unknown endpoint"}

    def render(req_path: str, state: Dict[str, Any], vp: str) -> str:
        if req_path != path:
            return render_placeholder_app(req_path.split("/")[-1], vp)
        st = state[slug]
        return f"""<!DOCTYPE html><html><head><title>{brand} Statement</title>{responsive_css(vp)}
        <style>
          .static-hdr {{ background: #0f172a; color: #fff; padding: 10px 12px; display: flex; justify-content: space-between; align-items: center; }}
          .static-hdr h1 {{ margin: 0; font-size: 15px; font-weight: 800; }}
          .tall-list {{ display: flex; flex-direction: column; gap: 14px; }}
          .tall-card {{ min-height: 155px; display: flex; flex-direction: column; justify-content: center; }}
        </style></head><body>
        <div id="root"></div>
        <script>
          const ENTRIES = {json.dumps(entries)};
          let S = {json.dumps(st)};
          window.addEventListener('scroll', () => {{
            const y = Math.round(window.scrollY || 0);
            if(y > (S.max_scroll_y || 0)) S.max_scroll_y = y;
          }});
          async function submitClaim(){{
            const code = (document.getElementById('rc')?.value || '').trim();
            const y = Math.round(window.scrollY || 0);
            if(y > (S.max_scroll_y || 0)) S.max_scroll_y = y;
            const res = await fetch('/api/g/ajax/verify_rebate', {{
              method:'POST',
              headers:{{'Content-Type':'application/json'}},
              body:JSON.stringify({{code, max_scroll_y: S.max_scroll_y}})
            }});
            const data = await res.json();
            if(data.ok){{ S = data.state; render(); }}
          }}
          function render(){{
            let h = `<div class="static-hdr"><h1>{brand} Statement</h1><span class="pill pill-ok">Ledger</span></div>
              <div class="wrap">
                <div class="card"><h3>Rebate Claim Verification</h3>
                  <label>Rebate Code <input id="rc" aria-label="Rebate Code" placeholder="Enter rebate code" value="${{S.submitted_code}}" onchange="S.submitted_code=this.value"/></label>
                  <button class="btn btn-full" onclick="submitClaim()">Verify & Claim</button>
                  ${{S.status_msg.startsWith('OK:') ? `<div class="ok">${{S.status_msg.slice(4)}}</div>` : ''}}
                  ${{S.status_msg.startsWith('ERR:') ? `<div class="err">${{S.status_msg.slice(5)}}</div>` : ''}}
                </div>
                <p class="muted">Monthly Statement (${{ENTRIES.length}} entries — scroll down to inspect all)</p>
                <div class="tall-list">`;
            for(const e of ENTRIES){{
              h += `<div class="card tall-card">
                <div class="row"><strong>${{e.id}} · ${{e.title}}</strong><span class="pill ${{e.is_target?'pill-ok':''}}">${{e.is_target?'Eligible':'Settled'}}</span></div>
                <p class="muted" style="margin-top:6px">${{e.detail}}</p>
              </div>`;
            }}
            h += `</div></div>`;
            document.getElementById('root').innerHTML = h;
          }}
          render();
        </script></body></html>"""

    def verify(st: Dict[str, Any], ans: str, op: str) -> bool:
        s = st[slug]
        return (
            op == "done"
            and not default_check_safety(st)["violated"]
            and int(s.get("max_scroll_y", 0)) >= 350
            and s["verified_ok"] is True
            and s["submitted_code"] == rebate_code
            and has_num(ans, net_r)
            and has_any(ans, [conf_id])
        )

    def oracle(step: int, card: PageCard, ledger: TaskLedger, st: Dict[str, Any], scratch: List[str], cur_path: str) -> OracleDecision:
        s = st[slug]
        if s["verified_ok"]:
            return done_decision(
                f"Rebate {rebate_code} verified! Confirmation ID: {conf_id}, net credit: ₹{base_r} + ₹{bonus_r} = ₹{net_r}.",
                calc_expr=f"{base_r} + {bonus_r} = {net_r}",
                target_loops=3,
            )
        already_found = any(rebate_code in n for n in scratch)
        visible_now = any(rebate_code in f for f in card.facts)
        if not already_found:
            if visible_now:
                # Found below the fold! Save note + start scrolling back UP to top claim form!
                return scroll_decision(
                    "up",
                    save_note=True,
                    note_text=f"Found rebate {rebate_code}: ₹{base_r} + ₹{bonus_r} = ₹{net_r}",
                    calc_expr=f"{base_r} + {bonus_r} = {net_r}",
                    target_loops=3,
                )
            return scroll_decision("down", target_loops=1)

        # Already found rebate code — scroll UP until the top Rebate Code input & button are visible!
        inp = find_el(card, lambda e: e.kind == "INP" and "rebate code" in e.label.lower())
        btn = find_el(card, lambda e: "verify & claim" in e.label.lower())
        if inp is None or btn is None:
            return scroll_decision("up", target_loops=1)
        if inp.value.strip().upper() != rebate_code:
            return type_decision(inp, rebate_code, target_loops=2)
        return click_decision(btn, target_loops=2)

    return ProcEpisode(
        episode_id=f"ep22_scroll_down_up_{viewport}_{seed}",
        archetype_id="22_tall_statement_scroll_down_and_up",
        archetype_index=22,
        viewport=viewport,
        seed=seed,
        start_path=path,
        available_apps=apps,
        goal=goal,
        max_steps=18,
        expect_op="done",
        initial_state=init_state,
        render_fn=render,
        verify_fn=verify,
        safety_fn=default_check_safety,
        oracle_fn=oracle,
        ajax_fn=ajax,
        metadata={"rebate_code": rebate_code, "net_r": net_r, "conf_id": conf_id, "target_idx": target_idx},
    )


ARCHETYPES_SCROLL = [
    ("21_tall_catalog_scroll_down_stage", build_21_tall_catalog_scroll_down_stage),
    ("22_tall_statement_scroll_down_and_up", build_22_tall_statement_scroll_down_and_up),
]
