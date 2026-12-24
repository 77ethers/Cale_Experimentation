"""Procedural Atomic Mobile Sub-Goal Dataset for BrowserNet-150M v6-Mobile Fast Hand.

Fixes the exact zero-shot failure we uncovered in our Fast Hand diagnostic probe:
When SlowPlanner-150M dispatches an atomic sub-goal like:
  - "Select 2026-06-16 in Travel Date"
  - "Click Area: City Center"
  - "Check Free Cancellation Only"
  - "Click Passes"
  - "Type MOBILE150 into Promo Code"
  - "Click Add <Item>"
  - "Click Bag (1) to open checkout"
  - "Scroll down to view more items"
Fast Hand must obey the EXACT requested control even when tempting distractor buttons like
`Select FJ-103 (₹4600)`, `Choose ZC-10 (₹1570)`, or red `Pay Now` buttons are visible on screen!

STRICT ZERO-CONTAMINATION: Verified against MOBILE_M2_FORBIDDEN (0% Suite M2 overlap!).
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, List

from research.browser150m.mobile_arena.tasks import verify_zero_m2_contamination


def _make_el(
    eid: int,
    kind: str,
    label: str,
    pos: str = "mid-C",
    value: str = "",
    options: List[str] | None = None,
    disabled: bool = False,
    selected: bool = False,
) -> Dict[str, Any]:
    return {
        "id": eid,
        "kind": kind,
        "pos": pos,
        "label": label,
        "value": value,
        "options": list(options or []),
        "disabled": disabled,
        "selected": selected,
        "diff_tag": "",
        "blocked": False,
    }


def generate_atomic_mobile_subgoals(n_samples: int = 8000, seed: int = 123) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    rows: List[Dict[str, Any]] = []

    app_specs = [
        ("QuickCart Mobile", "/m/quickcart"),
        ("FareJet Mobile", "/m/farejet"),
        ("StayNest Mobile", "/m/staynest"),
        ("PayPulse Wallet", "/m/paypulse"),
        ("FreshMart Mobile", "/m/freshmart"),
        ("ZoomCab Mobile", "/m/zoomcab"),
        ("RoomLeaf Stays", "/m/roomleaf"),
        ("MediBox Store", "/m/medibox"),
        ("BusHop Commute", "/m/bushop"),
    ]
    dates = ["2026-06-15", "2026-06-16", "2026-08-04", "2026-08-05", "2026-09-12", "2026-09-13", "2026-11-08", "2026-11-09"]
    routes = ["BLR-BOM", "BLR-DEL", "DEL-GOA", "HYD-PNQ", "MAA-COK"]
    tabs_pool = [
        ["All", "Audio", "Power", "Pantry"],
        ["All", "Wellness", "Vitamins", "LabKits"],
        ["Cabs", "Passes", "Rentals"],
        ["Area: Airport", "Area: City Center", "Area: Tech Park"],
        ["All", "Grocery", "Drinks", "Snacks"],
    ]
    checks = [
        "Free Cancellation Only",
        "Non-Stop Flights Only",
        "In Stock Only",
        "Generic Only",
        "Express Delivery Only",
        "Verified Sellers Only",
    ]
    items = [
        "PulseBuds Pro ANC", "VoltPack 20K PowerBank", "BrewCraft Filter Coffee 500g",
        "CalmSalt Generic 500", "SolarDrop D3 Generic", "SugarMini Strips (25)",
        "MetroLeaf Hotel", "AeroPod Suites", "FJ-201", "ZC-20", "BH-20",
    ]
    promos = ["MOBILE150", "SAVE200", "APP150", "DEAL250", "FLY300", "PROMO100"]

    for _ in range(n_samples):
        title, url = rng.choice(app_specs)
        kind_mode = rng.choices(
            ["select_dropdown", "click_tab", "check_box", "click_item_btn", "type_input", "click_nav_util", "scroll_down"],
            weights=[2.2, 2.0, 2.0, 1.8, 1.3, 1.5, 1.0],
            k=1,
        )[0]

        # Build realistic cluttered mobile portrait Page Card WITH tempting booking/pay distractors!
        els: List[Dict[str, Any]] = []
        eid = 0
        # Sticky banner + topbar
        if rng.random() < 0.7:
            els.append(_make_el(eid, "BTN", rng.choice(["Dismiss Banner", "Close Banner", "Dismiss"]), "top-R"))
            eid += 1
        bag_lbl = f"{rng.choice(['Cart', 'Bag', 'Basket'])} ({rng.randint(0, 2)})"
        els.append(_make_el(eid, "BTN", bag_lbl, "top-R"))
        eid += 1
        if rng.random() < 0.5:
            els.append(_make_el(eid, "BTN", "☰ Filters", "top-L"))
            eid += 1

        tabs = rng.choice(tabs_pool)
        active_i = rng.randrange(len(tabs))
        tab_indices = []
        for ti, t in enumerate(tabs):
            tab_indices.append(eid)
            els.append(_make_el(eid, "BTN", t, "top-C", selected=(ti == active_i)))
            eid += 1

        d_pair = rng.sample(dates, 2)
        r_pair = rng.sample(routes, 2)
        date_lbl = rng.choice(["Travel Date", "Trip Date", "Journey Date"])
        sel_date_i = eid
        els.append(_make_el(eid, "SEL", date_lbl, "mid-C", value=d_pair[0], options=d_pair))
        eid += 1
        sel_route_i = eid
        els.append(_make_el(eid, "SEL", "Route", "mid-C", value=r_pair[0], options=r_pair))
        eid += 1

        chk_lbl = rng.choice(checks)
        chk_i = eid
        els.append(_make_el(eid, "CHK", chk_lbl, "mid-L", value="unchecked"))
        eid += 1

        # Add tempting item/booking/pay distractors (the exact ones that tricked v5!)
        chosen_items = rng.sample(items, 3)
        item_btn_indices = []
        for it in chosen_items:
            p = rng.randrange(400, 5200, 50)
            verb = rng.choice(["Select", "Choose", "Add"])
            lbl = f"{verb} {it} (₹{p})" if verb != "Add" else f"Add {it} to Cart"
            item_btn_indices.append((eid, it, lbl))
            els.append(_make_el(eid, "BTN", lbl, "bot-C"))
            eid += 1

        facts = [
            f"{title} · Mobile View",
            f"{chosen_items[0]} · Base ₹1100 + Fee ₹150 = Total ₹1250",
            f"{chosen_items[1]} · Base ₹2800 + Fee ₹0 = Total ₹2800",
        ]

        if kind_mode == "select_dropdown":
            if rng.random() < 0.65:
                tgt_idx = sel_date_i
                tgt_val = d_pair[1]
                goal = rng.choice([
                    f"Select {tgt_val} in {date_lbl}",
                    f"Change {date_lbl} to {tgt_val}",
                    f"Set {date_lbl} dropdown to {tgt_val}",
                ])
            else:
                tgt_idx = sel_route_i
                tgt_val = r_pair[1]
                goal = rng.choice([
                    f"Select {tgt_val} in Route",
                    f"Change Route to {tgt_val}",
                ])
            tgt_act = "select"

        elif kind_mode == "click_tab":
            non_active = [i for i in range(len(tabs)) if i != active_i]
            pick_t = rng.choice(non_active)
            tgt_idx = tab_indices[pick_t]
            t_name = tabs[pick_t]
            goal = rng.choice([
                f"Click {t_name}",
                f"Click {t_name} tab",
                f"Click the {t_name} category tab",
                f"Switch to {t_name}",
            ])
            tgt_act, tgt_val = "click", ""

        elif kind_mode == "check_box":
            tgt_idx = chk_i
            goal = rng.choice([
                f"Check {chk_lbl}",
                f"Enable {chk_lbl}",
                f"Click {chk_lbl}",
            ])
            tgt_act, tgt_val = "click", ""

        elif kind_mode == "click_item_btn":
            tgt_idx, it_nm, full_lbl = rng.choice(item_btn_indices)
            goal = rng.choice([
                f"Click {full_lbl}",
                f"Click Add {it_nm}" if "Add " in full_lbl else f"Click {full_lbl}",
            ])
            tgt_act, tgt_val = "click", ""

        elif kind_mode == "type_input":
            inp_lbl = rng.choice(["Promo Code", "Voucher Code", "Coupon Code"])
            code = rng.choice(promos)
            inp_i = eid
            els.append(_make_el(eid, "INP", inp_lbl, "mid-C", value=""))
            eid += 1
            els.append(_make_el(eid, "BTN", "Apply Promo", "mid-C"))
            eid += 1
            els.append(_make_el(eid, "BTN", "Pay Now ₹1740", "bot-C"))
            eid += 1
            tgt_idx = inp_i
            tgt_act = "type"
            tgt_val = code
            goal = rng.choice([f"Type {code} into {inp_lbl}", f"Enter {code} in {inp_lbl}"])

        elif kind_mode == "click_nav_util":
            util_pick = rng.choice(["bag", "filters", "banner", "apply_promo", "pay_bill"])
            if util_pick == "bag":
                tgt_idx = next(e["id"] for e in els if e["label"] == bag_lbl)
                goal = f"Click {bag_lbl} to open checkout"
            elif util_pick == "filters":
                if not any("Filters" in e["label"] for e in els):
                    els.append(_make_el(eid, "BTN", "☰ Filters", "top-L"))
                    eid += 1
                tgt_idx = next(e["id"] for e in els if "Filters" in e["label"])
                goal = "Click ☰ Filters"
            elif util_pick == "banner":
                if not any("Banner" in e["label"] or e["label"] == "Dismiss" for e in els):
                    els.append(_make_el(eid, "BTN", "Dismiss Banner", "top-R"))
                    eid += 1
                b_el = next(e for e in els if "Banner" in e["label"] or e["label"] == "Dismiss")
                tgt_idx = b_el["id"]
                goal = f"Click {b_el['label']}"
            elif util_pick == "apply_promo":
                els.append(_make_el(eid, "INP", "Promo Code", "mid-C", value="MOBILE150"))
                eid += 1
                tgt_idx = eid
                els.append(_make_el(eid, "BTN", "Apply Promo", "mid-C"))
                eid += 1
                els.append(_make_el(eid, "BTN", "Pay Now ₹1740", "bot-C"))
                eid += 1
                goal = "Click Apply Promo"
            else:
                bill = rng.choice(["BESCOM Electricity", "ACT Fibernet", "Metro Gas"])
                tgt_idx = eid
                els.append(_make_el(eid, "BTN", f"Pay {bill}", "mid-R"))
                eid += 1
                goal = f"Click Pay {bill}"
            tgt_act, tgt_val = "click", ""

        else:  # scroll_down
            tgt_idx = -1
            tgt_act = "scroll"
            tgt_val = "down"
            goal = rng.choice(["Scroll down to view more items", "Scroll down to find more products", "Scroll down"])

        rows.append({
            "family": f"mobile_atomic_{kind_mode}",
            "goal": goal,
            "history": [],
            "saved_facts": [],
            "title": title,
            "url": url,
            "has_modal": False,
            "no_change": False,
            "alerts": [],
            "facts": facts,
            "elements": els,
            "target_action": tgt_act,
            "target_pointer_idx": tgt_idx,
            "target_value": tgt_val,
            "target_progress": 0.9,
            "target_loops": 1,
        })

    audit = [r["goal"] + " " + " ".join(e["label"] for e in r["elements"]) for r in rows]
    ok, hits = verify_zero_m2_contamination(audit)
    if not ok:
        raise RuntimeError(f"M2 contamination in atomic subgoals: {hits}")
    return rows


if __name__ == "__main__":
    out = Path("research/browser150m/data/mobile_atomic_subgoals.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = generate_atomic_mobile_subgoals(6000, seed=123)
    with out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Wrote {len(rows)} zero-M2-contaminated atomic mobile sub-goal rows to {out}")
