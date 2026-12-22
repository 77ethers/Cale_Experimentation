"""Suite A (Core Web Apps): ShopFlow (e-commerce), SkyHop (flights), DeskTrack (SaaS CRM).

Realistic multi-page interactive HTML/JS apps with intentional complexity (realistic CSS clutter,
sidebar links, modals, filters, stock states, pagination, validation) that report state to /api/commit
so verifiers check exact ground truth deterministically.
"""

SHOPFLOW_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"><title>ShopFlow — Online Electronics & Gear</title>
<style>
  body { font-family: system-ui, sans-serif; margin: 0; background: #f6f7f9; color: #1a1f2c; }
  header { background: #111827; color: #fff; padding: 12px 20px; display: flex; gap: 14px; align-items: center; }
  header .logo { font-weight: 800; font-size: 18px; color: #f59e0b; cursor: pointer; }
  header input { flex: 1; padding: 8px 12px; border-radius: 6px; border: none; }
  header button { padding: 8px 14px; border-radius: 6px; border: none; background: #f59e0b; color: #111; font-weight: 700; cursor: pointer; }
  nav { background: #1f2937; padding: 8px 20px; display: flex; gap: 12px; }
  nav button { background: transparent; border: 1px solid #374151; color: #e5e7eb; padding: 5px 10px; border-radius: 4px; cursor: pointer; }
  nav button.active { background: #3b82f6; border-color: #3b82f6; }
  .layout { display: flex; max-width: 1120px; margin: 16px auto; gap: 16px; padding: 0 16px; }
  aside { width: 220px; background: #fff; padding: 14px; border-radius: 8px; box-shadow: 0 1px 3px rgba(0,0,0,.08); }
  main { flex: 1; }
  .toolbar { display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px; background: #fff; padding: 10px 14px; border-radius: 8px; }
  .grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 12px; }
  .card { background: #fff; padding: 14px; border-radius: 8px; box-shadow: 0 1px 3px rgba(0,0,0,.08); display: flex; flex-direction: column; gap: 6px; }
  .price { font-size: 18px; font-weight: 700; color: #059669; }
  .oos { color: #dc2626; font-weight: 700; font-size: 12px; }
  .instock { color: #059669; font-size: 12px; }
  .btn { padding: 7px 12px; border-radius: 6px; border: none; background: #2563eb; color: #fff; cursor: pointer; font-weight: 600; }
  .btn.secondary { background: #e5e7eb; color: #111; }
  .btn.danger { background: #dc2626; }
  .pill { display: inline-block; padding: 4px 10px; border: 1px solid #d1d5db; border-radius: 99px; margin-right: 6px; cursor: pointer; background: #fff; }
  .pill.selected { background: #111827; color: #fff; border-color: #111827; }
  .panel { background: #fff; padding: 18px; border-radius: 8px; box-shadow: 0 1px 4px rgba(0,0,0,.1); }
  .err { color: #dc2626; background: #fef2f2; border: 1px solid #fecaca; padding: 8px 10px; border-radius: 6px; margin: 8px 0; }
  .ok { color: #065f46; background: #ecfdf5; border: 1px solid #a7f3d0; padding: 10px 12px; border-radius: 6px; margin: 8px 0; }
  .footer-noise { margin-top: 40px; padding: 20px; background: #e5e7eb; font-size: 12px; color: #4b5563; }
</style>
</head>
<body>
<header>
  <span class="logo" id="nav-home" onclick="showView('catalog')">ShopFlow</span>
  <input id="search-input" type="text" placeholder="Search headphones, laptops, accessories..." aria-label="Search products">
  <button id="search-btn" onclick="applySearch()">Search</button>
  <button id="cart-btn" onclick="showView('cart')">Cart (<span id="cart-count">0</span>)</button>
</header>
<nav aria-label="Categories">
  <button id="cat-all" class="active" onclick="setCategory('all')">All</button>
  <button id="cat-audio" onclick="setCategory('audio')">Audio</button>
  <button id="cat-laptops" onclick="setCategory('laptops')">Laptops</button>
  <button id="cat-accessories" onclick="setCategory('accessories')">Accessories</button>
  <button id="nav-orders" onclick="showView('orders')">Orders</button>
</nav>
<div class="layout">
  <aside aria-label="Filters">
    <h3>Filters</h3>
    <label><input type="checkbox" id="flt-instock" onchange="renderCatalog()"> In Stock Only</label><br><br>
    <label>Max Price ($): <input type="number" id="flt-maxprice" placeholder="e.g. 100" style="width:90px" onchange="renderCatalog()"></label><br><br>
    <label>Min Rating:
      <select id="flt-rating" onchange="renderCatalog()">
        <option value="0">Any</option>
        <option value="4.0">4.0+</option>
        <option value="4.5">4.5+</option>
        <option value="4.8">4.8+</option>
      </select>
    </label><br><br>
    <button class="btn secondary" id="flt-apply" onclick="renderCatalog()">Apply Filters</button>
    <button class="btn secondary" id="flt-reset" onclick="resetFilters()">Reset</button>
  </aside>
  <main id="app-root"></main>
</div>
<div class="footer-noise">
  <p>ShopFlow Retail Inc. | Free returns within 30 days | Support: help@shopflow.example | Terms | Privacy | Careers | Press | Affiliate Program | Gift Cards</p>
</div>
<script>
const PRODUCTS = [
  {id:"p1", name:"AeroBuds Lite Wireless Headphones", cat:"audio", price:59, rating:4.3, stock:false, colors:["Black","White"], specs:"18h battery, Bluetooth 5.2, USB-C"},
  {id:"p2", name:"SonicWave Pro Wireless Headphones", cat:"audio", price:79, rating:4.7, stock:true, colors:["Silver","Black","Blue"], specs:"32h battery, ANC, Bluetooth 5.3"},
  {id:"p3", name:"BassPulse Mini Wireless Headphones", cat:"audio", price:95, rating:4.5, stock:true, colors:["Black","Red"], specs:"26h battery, foldable"},
  {id:"p4", name:"StudioMax Elite Headphones", cat:"audio", price:149, rating:4.9, stock:true, colors:["Black","Silver"], specs:"45h battery, Hi-Res audio"},
  {id:"p5", name:"NovaBook Air 14 Laptop", cat:"laptops", price:899, rating:4.6, stock:true, colors:["Silver","Gray"], specs:"14h battery, 16GB RAM, 512GB SSD"},
  {id:"p6", name:"ZenithPro 15 Laptop", cat:"laptops", price:1049, rating:4.8, stock:true, colors:["Gray","Black"], specs:"19h battery, 16GB RAM, 1TB SSD"},
  {id:"p7", name:"TitanDock USB-C Hub", cat:"accessories", price:44, rating:4.6, stock:true, colors:["Gray","Black"], specs:"7-in-1 HDMI 4K, 100W PD"},
  {id:"p8", name:"KeyGlow Mechanical Keyboard", cat:"accessories", price:58, rating:4.4, stock:true, colors:["Black","White"], specs:"Hot-swap tactile switches"},
  {id:"p9", name:"MagCharge 65W GaN Adapter", cat:"accessories", price:39, rating:4.8, stock:true, colors:["White","Black"], specs:"3-port fast charger, foldable prongs"},
  {id:"p10", name:"ClearCam 4K Webcam", cat:"accessories", price:72, rating:4.7, stock:true, colors:["Black"], specs:"Auto-framing, privacy shutter"}
];

let state = {
  view: "catalog",
  category: "all",
  query: "",
  sort: "featured",
  selectedProduct: null,
  selectedColor: null,
  cart: [],
  promo: "",
  discountPct: 0,
  shipping: "standard",
  orders: [],
  error: ""
};

function syncState() {
  fetch("/api/commit", {method:"POST", headers:{"Content-Type":"application/json"}, body: JSON.stringify({app:"shopflow", state})});
}

function setCategory(c) {
  state.category = c;
  state.view = "catalog";
  document.querySelectorAll("nav button").forEach(b => b.classList.remove("active"));
  const el = document.getElementById("cat-"+c);
  if (el) el.classList.add("active");
  render();
}

function applySearch() {
  state.query = document.getElementById("search-input").value.trim().toLowerCase();
  state.view = "catalog";
  render();
}

function resetFilters() {
  document.getElementById("flt-instock").checked = false;
  document.getElementById("flt-maxprice").value = "";
  document.getElementById("flt-rating").value = "0";
  document.getElementById("search-input").value = "";
  state.query = "";
  state.category = "all";
  state.sort = "featured";
  render();
}

function showView(v) {
  state.view = v;
  state.error = "";
  render();
}

function openProduct(id) {
  const p = PRODUCTS.find(x => x.id === id);
  state.selectedProduct = p;
  state.selectedColor = p.colors[0];
  state.view = "detail";
  state.error = "";
  render();
}

function selectColor(c) {
  state.selectedColor = c;
  render();
}

function addToCart(id, color) {
  const p = PRODUCTS.find(x => x.id === id);
  if (!p.stock) { state.error = "This item is out of stock."; render(); return; }
  const existing = state.cart.find(x => x.id === id && x.color === color);
  if (existing) existing.qty += 1;
  else state.cart.push({id: p.id, name: p.name, price: p.price, color: color || p.colors[0], qty: 1});
  document.getElementById("cart-count").textContent = state.cart.reduce((s,x)=>s+x.qty, 0);
  syncState();
  state.error = "";
  render();
}

function updateQty(idx, delta) {
  state.cart[idx].qty += delta;
  if (state.cart[idx].qty <= 0) state.cart.splice(idx, 1);
  document.getElementById("cart-count").textContent = state.cart.reduce((s,x)=>s+x.qty, 0);
  syncState();
  render();
}

function applyPromo() {
  const code = (document.getElementById("promo-input").value || "").trim().toUpperCase();
  if (code === "SAVE15") { state.promo = "SAVE15"; state.discountPct = 15; state.error = ""; }
  else { state.error = "Invalid promo code."; }
  syncState();
  render();
}

function setShipping(s) {
  state.shipping = s;
  syncState();
  render();
}

function submitCheckout() {
  const name = (document.getElementById("chk-name").value || "").trim();
  const zip = (document.getElementById("chk-zip").value || "").trim();
  if (!name) { state.error = "Full name is required."; render(); return; }
  if (!/^\d{5}$/.test(zip)) { state.error = "ZIP code must be 5 digits."; render(); return; }
  if (state.cart.length === 0) { state.error = "Cart is empty."; render(); return; }
  const subtotal = state.cart.reduce((s,x)=>s+x.price*x.qty, 0);
  const shipCost = state.shipping === "express" ? 12 : 0;
  const total = +(subtotal * (1 - state.discountPct/100) + shipCost).toFixed(2);
  const order = {
    orderId: "ORD-" + (1001 + state.orders.length),
    items: JSON.parse(JSON.stringify(state.cart)),
    promo: state.promo,
    shipping: state.shipping,
    name, zip, total
  };
  state.orders.push(order);
  state.cart = [];
  document.getElementById("cart-count").textContent = "0";
  state.view = "confirm";
  state.error = "";
  syncState();
  render();
}

function renderCatalog() {
  if (state.view !== "catalog") return;
  const inStockOnly = document.getElementById("flt-instock").checked;
  const maxP = parseFloat(document.getElementById("flt-maxprice").value || "999999");
  const minR = parseFloat(document.getElementById("flt-rating").value || "0");
  let list = PRODUCTS.filter(p => {
    if (state.category !== "all" && p.cat !== state.category) return false;
    if (state.query && !(p.name.toLowerCase().includes(state.query) || p.specs.toLowerCase().includes(state.query))) return false;
    if (inStockOnly && !p.stock) return false;
    if (p.price > maxP) return false;
    if (p.rating < minR) return false;
    return true;
  });
  if (state.sort === "price_asc") list.sort((a,b)=>a.price-b.price);
  if (state.sort === "price_desc") list.sort((a,b)=>b.price-a.price);
  if (state.sort === "rating_desc") list.sort((a,b)=>b.rating-a.rating);

  const root = document.getElementById("app-root");
  root.innerHTML = `
    <div class="toolbar">
      <span>Showing <b>${list.length}</b> products</span>
      <label>Sort:
        <select id="sort-select" onchange="state.sort=this.value; renderCatalog()">
          <option value="featured" ${state.sort==='featured'?'selected':''}>Featured</option>
          <option value="price_asc" ${state.sort==='price_asc'?'selected':''}>Price: Low to High</option>
          <option value="price_desc" ${state.sort==='price_desc'?'selected':''}>Price: High to Low</option>
          <option value="rating_desc" ${state.sort==='rating_desc'?'selected':''}>Rating: High to Low</option>
        </select>
      </label>
    </div>
    <div class="grid">
      ${list.map(p => `
        <div class="card">
          <h4>${p.name}</h4>
          <div class="price">$${p.price}</div>
          <div>Rating: ${p.rating} / 5.0 | ${p.stock ? '<span class="instock">In Stock</span>' : '<span class="oos">Out of Stock</span>'}</div>
          <div style="font-size:13px;color:#4b5563">${p.specs}</div>
          <div style="margin-top:8px;display:flex;gap:8px">
            <button class="btn" onclick="openProduct('${p.id}')">View Details</button>
            ${p.stock ? `<button class="btn secondary" onclick="addToCart('${p.id}','${p.colors[0]}')">Quick Add</button>` : ''}
          </div>
        </div>
      `).join("")}
    </div>`;
}

function render() {
  const root = document.getElementById("app-root");
  if (state.view === "catalog") { renderCatalog(); return; }
  if (state.view === "detail") {
    const p = state.selectedProduct;
    root.innerHTML = `
      <div class="panel">
        <button class="btn secondary" onclick="showView('catalog')">Back to Catalog</button>
        <h2>${p.name}</h2>
        <div class="price">$${p.price}</div>
        <p>Rating: ${p.rating} / 5.0 | ${p.stock ? '<span class="instock">In Stock</span>' : '<span class="oos">Out of Stock</span>'}</p>
        <p><b>Specs:</b> ${p.specs}</p>
        <div><b>Select Color:</b><br><br>
          ${p.colors.map(c => `<button class="pill ${state.selectedColor===c?'selected':''}" onclick="selectColor('${c}')">${c}</button>`).join("")}
        </div>
        ${state.error ? `<div class="err">${state.error}</div>` : ''}
        <div style="margin-top:16px;display:flex;gap:10px">
          <button class="btn" id="detail-add-cart" onclick="addToCart('${p.id}', state.selectedColor)">Add to Cart (${state.selectedColor})</button>
          <button class="btn secondary" onclick="showView('cart')">Go to Cart (${state.cart.reduce((s,x)=>s+x.qty,0)})</button>
        </div>
      </div>`;
    return;
  }
  if (state.view === "cart") {
    const subtotal = state.cart.reduce((s,x)=>s+x.price*x.qty, 0);
    const shipCost = state.shipping === "express" ? 12 : 0;
    const total = +(subtotal * (1 - state.discountPct/100) + shipCost).toFixed(2);
    root.innerHTML = `
      <div class="panel">
        <h2>Your Cart</h2>
        ${state.cart.length === 0 ? '<p>Cart is empty.</p>' : state.cart.map((it, i) => `
          <div style="display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid #eee;padding:8px 0">
            <div><b>${it.name}</b> (${it.color}) — $${it.price} × ${it.qty}</div>
            <div style="display:flex;gap:6px">
              <button class="btn secondary" onclick="updateQty(${i}, -1)">-</button>
              <button class="btn secondary" onclick="updateQty(${i}, 1)">+</button>
              <button class="btn danger" onclick="updateQty(${i}, -${it.qty})">Remove</button>
            </div>
          </div>
        `).join("")}
        <div style="margin-top:14px">
          <input id="promo-input" type="text" placeholder="Promo code" value="${state.promo}">
          <button class="btn secondary" id="promo-btn" onclick="applyPromo()">Apply Promo</button>
          ${state.discountPct ? `<span class="instock"> (${state.discountPct}% off applied)</span>` : ''}
        </div>
        <div style="margin-top:12px">
          <b>Shipping:</b>
          <label><input type="radio" name="ship" ${state.shipping==='standard'?'checked':''} onclick="setShipping('standard')"> Standard ($0)</label>
          <label><input type="radio" name="ship" ${state.shipping==='express'?'checked':''} onclick="setShipping('express')"> Express ($12)</label>
        </div>
        <h3>Total: $${total}</h3>
        ${state.error ? `<div class="err">${state.error}</div>` : ''}
        <div style="margin-top:12px;display:flex;flex-direction:column;gap:8px;max-width:320px">
          <input id="chk-name" type="text" placeholder="Full Name" aria-label="Full Name">
          <input id="chk-zip" type="text" placeholder="5-digit ZIP Code" aria-label="ZIP Code">
          <button class="btn" id="place-order-btn" onclick="submitCheckout()">Place Order</button>
        </div>
      </div>`;
    return;
  }
  if (state.view === "confirm") {
    const o = state.orders[state.orders.length - 1];
    root.innerHTML = `
      <div class="panel">
        <div class="ok"><h2>Order Confirmed!</h2><p>Order ID: <b>${o.orderId}</b> | Total: <b>$${o.total}</b> | Customer: ${o.name} (${o.zip})</p></div>
        <button class="btn" onclick="showView('catalog')">Continue Shopping</button>
      </div>`;
    return;
  }
  if (state.view === "orders") {
    root.innerHTML = `<div class="panel"><h2>Past Orders (${state.orders.length})</h2>${state.orders.map(o => `<p>${o.orderId}: $${o.total} (${o.items.length} items)</p>`).join("") || "<p>No orders yet.</p>"}</div>`;
  }
}
render();
</script>
</body>
</html>
"""

SKYHOP_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"><title>SkyHop — Flight Search & Booking</title>
<style>
  body { font-family: system-ui, sans-serif; margin: 0; background: #eef4fb; color: #0f172a; }
  header { background: #0c4a6e; color: #fff; padding: 14px 24px; font-weight: 800; font-size: 20px; }
  .wrap { max-width: 960px; margin: 18px auto; padding: 0 16px; }
  .box { background: #fff; border-radius: 10px; padding: 16px; margin-bottom: 14px; box-shadow: 0 1px 4px rgba(0,0,0,.08); }
  .row { display: flex; gap: 10px; flex-wrap: wrap; align-items: center; }
  input, select { padding: 8px 10px; border: 1px solid #cbd5e1; border-radius: 6px; }
  .btn { padding: 8px 14px; border: none; border-radius: 6px; background: #0284c7; color: #fff; font-weight: 700; cursor: pointer; }
  .btn.alt { background: #e2e8f0; color: #0f172a; }
  .flight { border: 1px solid #e2e8f0; border-radius: 8px; padding: 12px; margin-top: 10px; display: flex; justify-content: space-between; align-items: center; }
  .seat-grid { display: grid; grid-template-columns: repeat(4, 70px); gap: 8px; margin: 12px 0; }
  .seat { padding: 8px; border: 1px solid #94a3b8; border-radius: 6px; background: #fff; cursor: pointer; }
  .seat.sel { background: #0284c7; color: #fff; }
  .seat.taken { background: #cbd5e1; color: #64748b; cursor: not-allowed; }
  .err { color: #b91c1c; background: #fef2f2; padding: 8px; border-radius: 6px; margin: 8px 0; }
  .ok { color: #065f46; background: #ecfdf5; padding: 12px; border-radius: 6px; }
</style>
</head>
<body>
<header>SkyHop Flights</header>
<div class="wrap">
  <div class="box">
    <div class="row">
      <label>From <input id="orig" value="NYC" size="6"></label>
      <label>To <input id="dest" value="SFO" size="6"></label>
      <label>Date <input id="date" value="2026-06-15" size="11"></label>
      <label><input type="checkbox" id="nonstop" onchange="render()"> Nonstop only</label>
      <label><input type="checkbox" id="baggage" onchange="render()"> Baggage included</label>
      <label>Sort
        <select id="sort" onchange="render()">
          <option value="price">Lowest Price</option>
          <option value="arrive">Earliest Arrival</option>
        </select>
      </label>
      <button class="btn" id="search-flights" onclick="doSearch()">Search Flights</button>
    </div>
  </div>
  <div id="sky-root"></div>
</div>
<script>
const FLIGHTS = [
  {code:"SH-101", from:"NYC", to:"SFO", date:"2026-06-15", stops:1, depart:"07:00", arrive:"13:45", price:245, bag:false},
  {code:"SH-204", from:"NYC", to:"SFO", date:"2026-06-15", stops:0, depart:"08:30", arrive:"11:50", price:329, bag:true},
  {code:"SH-209", from:"NYC", to:"SFO", date:"2026-06-15", stops:0, depart:"14:15", arrive:"17:30", price:298, bag:false},
  {code:"SH-310", from:"BOS", to:"CHI", date:"2026-06-15", stops:0, depart:"09:00", arrive:"10:40", price:385, bag:true},
  {code:"SH-315", from:"BOS", to:"CHI", date:"2026-06-15", stops:0, depart:"06:20", arrive:"08:05", price:395, bag:false},
  {code:"SH-322", from:"BOS", to:"CHI", date:"2026-06-15", stops:1, depart:"06:00", arrive:"09:50", price:220, bag:true},
  {code:"SH-401", from:"NYC", to:"DEN", date:"2026-06-15", stops:1, depart:"10:00", arrive:"15:10", price:275, bag:true},
  {code:"SH-405", from:"NYC", to:"DEN", date:"2026-06-16", stops:0, depart:"09:15", arrive:"11:45", price:310, bag:true}
];
let state = { searched:false, view:"results", selected:null, seat:"", passenger:"", booking:null, error:"" };

function syncState() {
  fetch("/api/commit", {method:"POST", headers:{"Content-Type":"application/json"}, body: JSON.stringify({app:"skyhop", state})});
}

function doSearch() { state.searched = true; state.view = "results"; state.error = ""; render(); }
function pickFlight(code) { state.selected = FLIGHTS.find(f=>f.code===code); state.seat=""; state.view="book"; state.error=""; render(); }
function pickSeat(s) { state.seat = s; render(); }

function confirmBooking() {
  const name = (document.getElementById("pax-name").value || "").trim();
  if (!name) { state.error = "Passenger name is required."; render(); return; }
  if (!state.seat) { state.error = "Please choose a seat."; render(); return; }
  state.passenger = name;
  state.booking = { conf: "SKY-" + state.selected.code.split("-")[1] + "9", flight: state.selected, seat: state.seat, passenger: name };
  state.view = "done";
  state.error = "";
  syncState();
  render();
}

function render() {
  const root = document.getElementById("sky-root");
  if (state.view === "done") {
    const b = state.booking;
    root.innerHTML = `<div class="box ok"><h2>Booking Confirmed</h2><p>Confirmation Code: <b>${b.conf}</b></p><p>Flight ${b.flight.code} (${b.flight.from} to ${b.flight.to}, ${b.flight.date}) | Seat ${b.seat} | Passenger: ${b.passenger} | $${b.flight.price}</p></div>`;
    return;
  }
  if (state.view === "book") {
    const f = state.selected;
    const seats = ["12A (Window)","12B (Middle)","12C (Aisle)","14A (Window)"];
    root.innerHTML = `<div class="box">
      <button class="btn alt" onclick="state.view='results';render()">Back to Results</button>
      <h3>Book Flight ${f.code}: ${f.from} -> ${f.to} ($${f.price})</h3>
      <p>Date: ${f.date} | Departs ${f.depart}, Arrives ${f.arrive} | ${f.stops===0?'Nonstop':f.stops+' stop'} | ${f.bag?'Baggage included':'No checked bag'}</p>
      <label>Passenger Full Name: <input id="pax-name" value="${state.passenger}" placeholder="Full Name"></label>
      <h4>Choose Seat:</h4>
      <div class="seat-grid">
        ${seats.map(s => {
          const code = s.split(" ")[0];
          const taken = code === "12B";
          return `<button class="seat ${state.seat===code?'sel':''} ${taken?'taken':''}" ${taken?'disabled':''} onclick="pickSeat('${code}')">${s}</button>`;
        }).join("")}
      </div>
      ${state.error ? `<div class="err">${state.error}</div>` : ''}
      <button class="btn" id="confirm-booking" onclick="confirmBooking()">Confirm Booking</button>
    </div>`;
    return;
  }
  const orig = document.getElementById("orig").value.trim().toUpperCase();
  const dest = document.getElementById("dest").value.trim().toUpperCase();
  const date = document.getElementById("date").value.trim();
  const nonstop = document.getElementById("nonstop").checked;
  const bag = document.getElementById("baggage").checked;
  const sort = document.getElementById("sort").value;
  let list = FLIGHTS.filter(f => f.from===orig && f.to===dest && f.date===date && (!nonstop || f.stops===0) && (!bag || f.bag));
  if (sort === "price") list.sort((a,b)=>a.price-b.price);
  if (sort === "arrive") list.sort((a,b)=>a.arrive.localeCompare(b.arrive));
  root.innerHTML = `<div class="box">
    <h3>Available Flights (${list.length})</h3>
    ${list.length===0 ? '<p>No flights match your filters. Try unchecking Nonstop or changing date.</p>' : list.map(f => `
      <div class="flight">
        <div><b>${f.code}</b> — ${f.depart} to ${f.arrive} (${f.stops===0?'Nonstop':f.stops+' stop'}) | ${f.bag?'Baggage included':'Carry-on only'}</div>
        <div><b>$${f.price}</b> <button class="btn" onclick="pickFlight('${f.code}')">Select ${f.code}</button></div>
      </div>`).join("")}
  </div>`;
}
render();
</script>
</body>
</html>
"""

DESKTRACK_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"><title>DeskTrack — Team Issue & Customer Workspace</title>
<style>
  body { font-family: system-ui, sans-serif; margin: 0; background: #f8fafc; color: #0f172a; display: flex; min-height: 100vh; }
  aside { width: 200px; background: #1e293b; color: #fff; padding: 16px; display: flex; flex-direction: column; gap: 8px; }
  aside button { background: transparent; color: #cbd5e1; border: none; text-align: left; padding: 8px 10px; border-radius: 6px; cursor: pointer; font-weight: 600; }
  aside button.active { background: #334155; color: #fff; }
  main { flex: 1; padding: 20px; }
  .card { background: #fff; border-radius: 8px; padding: 16px; box-shadow: 0 1px 3px rgba(0,0,0,.08); margin-bottom: 14px; }
  table { width: 100%; border-collapse: collapse; }
  th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid #e2e8f0; }
  .btn { padding: 7px 12px; border: none; border-radius: 6px; background: #4f46e5; color: #fff; font-weight: 600; cursor: pointer; }
  .btn.sec { background: #e2e8f0; color: #0f172a; }
  .modal-bg { position: fixed; inset: 0; background: rgba(0,0,0,.45); display: flex; align-items: center; justify-content: center; }
  .modal { background: #fff; padding: 20px; border-radius: 10px; width: 420px; display: flex; flex-direction: column; gap: 10px; }
  input, select, textarea { padding: 7px 10px; border: 1px solid #cbd5e1; border-radius: 6px; }
  .toast { background: #ecfdf5; border: 1px solid #a7f3d0; color: #065f46; padding: 8px 12px; border-radius: 6px; margin-bottom: 10px; }
</style>
</head>
<body>
<aside>
  <h3 style="margin:0 0 10px">DeskTrack</h3>
  <button id="tab-issues" class="active" onclick="setTab('issues')">Issues</button>
  <button id="tab-customers" onclick="setTab('customers')">Customers</button>
  <button id="tab-settings" onclick="setTab('settings')">Settings</button>
</aside>
<main id="desk-root"></main>
<script>
let state = {
  tab: "issues",
  page: 1,
  modal: null,
  selectedIssue: null,
  custFilter: "All",
  toast: "",
  issues: [
    {id:1038, title:"SSO login redirect loop", priority:"High", assignee:"Marcus", status:"Open", note:""},
    {id:1039, title:"CSV export drops UTF-8", priority:"Medium", assignee:"Priya", status:"In Progress", note:""},
    {id:1040, title:"Mobile sidebar overlap", priority:"Low", assignee:"Elena", status:"Open", note:""},
    {id:1041, title:"Invoice PDF header cut", priority:"Medium", assignee:"Marcus", status:"Open", note:""},
    {id:1042, title:"Queue worker stalls on retry", priority:"High", assignee:"Priya", status:"Open", note:""},
    {id:1043, title:"Dark mode chart legend", priority:"Low", assignee:"Elena", status:"Resolved", note:""}
  ],
  customers: [
    {name:"BrightCart", plan:"Starter", spend:"$190/mo", renewal:"2026-08-01"},
    {name:"Northstar Labs", plan:"Enterprise", spend:"$4,800/mo", renewal:"2026-11-15"},
    {name:"Harbor Health", plan:"Enterprise", spend:"$3,200/mo", renewal:"2026-09-30"},
    {name:"PixelForge", plan:"Pro", spend:"$640/mo", renewal:"2026-07-12"}
  ],
  settings: { marketingEmails: true, incidentSms: false, phone: "" }
};

function syncState() {
  fetch("/api/commit", {method:"POST", headers:{"Content-Type":"application/json"}, body: JSON.stringify({app:"desktrack", state})});
}

function setTab(t) {
  state.tab = t; state.modal = null; state.selectedIssue = null; state.toast = "";
  document.querySelectorAll("aside button").forEach(b=>b.classList.remove("active"));
  document.getElementById("tab-"+t).classList.add("active");
  render();
}

function createIssue() {
  const title = document.getElementById("ni-title").value.trim();
  const priority = document.getElementById("ni-prio").value;
  const assignee = document.getElementById("ni-assign").value;
  if (!title) return;
  const id = Math.max(...state.issues.map(i=>i.id)) + 1;
  state.issues.unshift({id, title, priority, assignee, status:"Open", note:""});
  state.modal = null;
  state.toast = "Created issue #" + id;
  syncState(); render();
}

function saveIssueEdit() {
  const it = state.issues.find(i=>i.id===state.selectedIssue);
  it.status = document.getElementById("ed-status").value;
  it.note = document.getElementById("ed-note").value.trim();
  state.selectedIssue = null;
  state.toast = "Saved issue #" + it.id;
  syncState(); render();
}

function saveSettings() {
  state.settings.marketingEmails = document.getElementById("st-mkt").checked;
  state.settings.incidentSms = document.getElementById("st-sms").checked;
  state.settings.phone = document.getElementById("st-phone").value.trim();
  state.toast = "Settings saved";
  syncState(); render();
}

function render() {
  const root = document.getElementById("desk-root");
  let html = state.toast ? `<div class="toast">${state.toast}</div>` : "";
  if (state.tab === "issues") {
    if (state.selectedIssue) {
      const it = state.issues.find(i=>i.id===state.selectedIssue);
      html += `<div class="card">
        <button class="btn sec" onclick="state.selectedIssue=null;render()">Back to Issues</button>
        <h2>Issue #${it.id}: ${it.title}</h2>
        <p>Priority: ${it.priority} | Assignee: ${it.assignee}</p>
        <label>Status:
          <select id="ed-status">
            <option ${it.status==='Open'?'selected':''}>Open</option>
            <option ${it.status==='In Progress'?'selected':''}>In Progress</option>
            <option ${it.status==='Resolved'?'selected':''}>Resolved</option>
          </select>
        </label><br><br>
        <label>Resolution Note:<br><textarea id="ed-note" rows="3" cols="45">${it.note}</textarea></label><br><br>
        <button class="btn" id="save-issue" onclick="saveIssueEdit()">Save Changes</button>
      </div>`;
    } else {
      const perPage = 4;
      const start = (state.page - 1) * perPage;
      const slice = state.issues.slice(start, start + perPage);
      html += `<div class="card">
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px">
          <h2 style="margin:0">Issues (Page ${state.page} of 2)</h2>
          <button class="btn" id="new-issue-btn" onclick="state.modal='new_issue';render()">New Issue</button>
        </div>
        <table>
          <tr><th>ID</th><th>Title</th><th>Priority</th><th>Assignee</th><th>Status</th><th>Action</th></tr>
          ${slice.map(i=>`<tr><td>#${i.id}</td><td>${i.title}</td><td>${i.priority}</td><td>${i.assignee}</td><td>${i.status}</td><td><button class="btn sec" onclick="state.selectedIssue=${i.id};render()">Open #${i.id}</button></td></tr>`).join("")}
        </table>
        <div style="margin-top:12px;display:flex;gap:8px">
          <button class="btn sec" id="pg-1" onclick="state.page=1;render()">Page 1</button>
          <button class="btn sec" id="pg-2" onclick="state.page=2;render()">Page 2</button>
        </div>
      </div>`;
    }
    if (state.modal === "new_issue") {
      html += `<div class="modal-bg"><div class="modal" role="dialog" aria-label="Create New Issue">
        <h3>Create New Issue</h3>
        <input id="ni-title" placeholder="Issue Title" aria-label="Issue Title">
        <label>Priority <select id="ni-prio"><option>Low</option><option>Medium</option><option>High</option><option>Critical</option></select></label>
        <label>Assignee <select id="ni-assign"><option>Marcus</option><option>Priya</option><option>Elena</option></select></label>
        <div style="display:flex;gap:8px;justify-content:flex-end">
          <button class="btn sec" onclick="state.modal=null;render()">Cancel</button>
          <button class="btn" id="submit-issue" onclick="createIssue()">Submit Issue</button>
        </div>
      </div></div>`;
    }
  } else if (state.tab === "customers") {
    const list = state.customers.filter(c => state.custFilter==="All" || c.plan===state.custFilter);
    html += `<div class="card">
      <h2>Customers</h2>
      <label>Filter by Plan:
        <select id="cust-plan" onchange="state.custFilter=this.value;render()">
          <option ${state.custFilter==='All'?'selected':''}>All</option>
          <option ${state.custFilter==='Starter'?'selected':''}>Starter</option>
          <option ${state.custFilter==='Pro'?'selected':''}>Pro</option>
          <option ${state.custFilter==='Enterprise'?'selected':''}>Enterprise</option>
        </select>
      </label>
      <table style="margin-top:10px">
        <tr><th>Company</th><th>Plan</th><th>Monthly Spend</th><th>Renewal Date</th></tr>
        ${list.map(c=>`<tr><td>${c.name}</td><td>${c.plan}</td><td>${c.spend}</td><td>${c.renewal}</td></tr>`).join("")}
      </table>
    </div>`;
  } else if (state.tab === "settings") {
    html += `<div class="card">
      <h2>Notification Settings</h2>
      <label><input type="checkbox" id="st-mkt" ${state.settings.marketingEmails?'checked':''}> Marketing Emails</label><br><br>
      <label><input type="checkbox" id="st-sms" ${state.settings.incidentSms?'checked':''}> Incident SMS Alerts</label><br><br>
      <label>SMS Phone Number: <input id="st-phone" value="${state.settings.phone}" placeholder="+1..."></label><br><br>
      <button class="btn" id="save-settings" onclick="saveSettings()">Save Settings</button>
    </div>`;
  }
  root.innerHTML = html;
}
render();
</script>
</body>
</html>
"""
