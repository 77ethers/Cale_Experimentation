"""Suite B (NEVER-SEEN Held-Out Sites — zero overlap with Suite A in HTML/widgets/patterns).

- VaultBank: custom div-based controls (role="button", data-action, NO native <select>), icon sidebar, 2-step confirmation modal.
- GridDocs: async AJAX-delayed Kanban board (120ms render), card modal editing, nested accordions.
- MedPortal: clinic tab comparison, specialty/insurance filters, calendar slot picker, strict ID regex validation.
"""

VAULTBANK_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"><title>VaultBank — Digital Treasury</title>
<style>
  body { font-family: Inter, system-ui, sans-serif; margin: 0; background: #0f172a; color: #e2e8f0; display: flex; min-height: 100vh; }
  .rail { width: 72px; background: #020617; display: flex; flex-direction: column; align-items: center; padding: 16px 0; gap: 14px; }
  .rail-item { width: 44px; height: 44px; border-radius: 10px; display: flex; align-items: center; justify-content: center; cursor: pointer; background: #1e293b; color: #94a3b8; }
  .rail-item.on { background: #10b981; color: #020617; }
  .content { flex: 1; padding: 22px; }
  .surface { background: #1e293b; border-radius: 12px; padding: 18px; margin-bottom: 14px; border: 1px solid #334155; }
  .chip { display: inline-block; padding: 7px 14px; border-radius: 8px; background: #334155; color: #f8fafc; cursor: pointer; margin-right: 8px; user-select: none; }
  .chip.on { background: #10b981; color: #022c22; font-weight: 700; }
  .cta { display: inline-block; padding: 9px 16px; border-radius: 8px; background: #10b981; color: #022c22; font-weight: 700; cursor: pointer; user-select: none; }
  .cta.ghost { background: #334155; color: #e2e8f0; }
  .cta.warn { background: #f43f5e; color: #fff; }
  input { background: #0f172a; color: #fff; border: 1px solid #475569; padding: 8px 10px; border-radius: 8px; }
  table { width: 100%; border-collapse: collapse; margin-top: 10px; }
  th, td { padding: 8px; text-align: left; border-bottom: 1px solid #334155; }
  .overlay { position: fixed; inset: 0; background: rgba(2,6,23,.75); display: flex; align-items: center; justify-content: center; }
  .dialog { background: #1e293b; border: 1px solid #475569; padding: 20px; border-radius: 12px; width: 380px; }
  .badge { padding: 3px 8px; border-radius: 99px; font-size: 12px; background: #065f46; color: #a7f3d0; }
  .badge.frozen { background: #881337; color: #fecdd3; }
  .err { color: #fda4af; background: #4c0519; padding: 8px 10px; border-radius: 8px; margin-top: 8px; }
</style>
</head>
<body>
<div class="rail" aria-label="VaultBank Sidebar">
  <div class="rail-item on" role="button" tabindex="0" title="Overview & Transfers" aria-label="Overview and Transfers" onclick="go('overview')">
    <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M3 9l9-7 9 7v11a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/></svg>
  </div>
  <div class="rail-item" role="button" tabindex="0" title="Transactions Ledger" aria-label="Transactions" onclick="go('txns')">
    <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><line x1="8" y1="6" x2="21" y2="6"/><line x1="8" y1="12" x2="21" y2="12"/><line x1="8" y1="18" x2="21" y2="18"/></svg>
  </div>
  <div class="rail-item" role="button" tabindex="0" title="Cards & Controls" aria-label="Cards" onclick="go('cards')">
    <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="2" y="5" width="20" height="14" rx="2"/><line x1="2" y1="10" x2="22" y2="10"/></svg>
  </div>
  <div class="rail-item" role="button" tabindex="0" title="Statements" aria-label="Statements" onclick="go('statements')">
    <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/></svg>
  </div>
</div>
<div class="content" id="vb-root"></div>
<script>
let state = {
  section: "overview",
  fromAcct: "Checking",
  toAcct: "Savings",
  amount: "",
  memo: "",
  pendingTransfer: null,
  transfers: [],
  balances: { Checking: 4200, Savings: 8150, "Business Checking": 19420 },
  txnCat: "All",
  txnMonth: "All",
  cards: [
    {id:"c1", name:"Primary Debit Card", last4:"4410", frozen:false},
    {id:"c2", name:"Virtual Travel Card", last4:"8821", frozen:false}
  ],
  stmtAcct: "Checking",
  error: ""
};
const TXNS = [
  {date:"2026-03-04", month:"March", merchant:"Bistro Verde", cat:"Dining", amount:64.50},
  {date:"2026-03-11", month:"March", merchant:"CloudHost", cat:"Software", amount:120.00},
  {date:"2026-03-18", month:"March", merchant:"Ramen House", cat:"Dining", amount:38.25},
  {date:"2026-02-22", month:"February", merchant:"Pasta Bar", cat:"Dining", amount:52.00}
];
const STMTS = {
  "Checking": {q1_end:"$4,200.00", fees:"$0.00"},
  "Savings": {q1_end:"$8,150.00", fees:"$0.00"},
  "Business Checking": {q1_end:"$19,420.75", fees:"$15.00"}
};

function syncState() {
  fetch("/api/commit", {method:"POST", headers:{"Content-Type":"application/json"}, body: JSON.stringify({app:"vaultbank", state})});
}

function go(s) {
  state.section = s; state.error = ""; state.pendingTransfer = null;
  document.querySelectorAll(".rail-item").forEach((el,i)=>el.classList.toggle("on", ["overview","txns","cards","statements"][i]===s));
  render();
}

function reviewTransfer() {
  const amt = parseFloat(document.getElementById("vb-amt").value || "0");
  const memo = (document.getElementById("vb-memo").value || "").trim();
  state.amount = document.getElementById("vb-amt").value;
  state.memo = memo;
  if (!(amt > 0)) { state.error = "Enter a positive transfer amount."; render(); return; }
  if (state.fromAcct === state.toAcct) { state.error = "Source and destination accounts must differ."; render(); return; }
  state.pendingTransfer = { from: state.fromAcct, to: state.toAcct, amount: amt, memo };
  state.error = "";
  render();
}

function executeTransfer() {
  const t = state.pendingTransfer;
  state.balances[t.from] -= t.amount;
  state.balances[t.to] += t.amount;
  state.transfers.push(t);
  state.pendingTransfer = null;
  state.amount = ""; state.memo = "";
  syncState(); render();
}

function toggleFreeze(cid) {
  const c = state.cards.find(x=>x.id===cid);
  c.frozen = !c.frozen;
  syncState(); render();
}

function render() {
  const root = document.getElementById("vb-root");
  if (state.section === "overview") {
    root.innerHTML = `
      <h2>VaultBank Accounts</h2>
      <div class="surface">
        ${Object.entries(state.balances).map(([k,v])=>`<div style="display:flex;justify-content:space-between;padding:6px 0"><span>${k}</span><b>$${v.toFixed(2)}</b></div>`).join("")}
      </div>
      <div class="surface">
        <h3>Quick Internal Transfer</h3>
        <div>From Account:
          ${["Checking","Savings","Business Checking"].map(a=>`<div role="button" tabindex="0" class="chip ${state.fromAcct===a?'on':''}" onclick="state.fromAcct='${a}';render()">From: ${a}</div>`).join("")}
        </div><br>
        <div>To Account:
          ${["Checking","Savings","Business Checking"].map(a=>`<div role="button" tabindex="0" class="chip ${state.toAcct===a?'on':''}" onclick="state.toAcct='${a}';render()">To: ${a}</div>`).join("")}
        </div><br>
        <input id="vb-amt" type="number" placeholder="Amount ($)" value="${state.amount}" aria-label="Transfer Amount">
        <input id="vb-memo" type="text" placeholder="Memo" value="${state.memo}" aria-label="Transfer Memo">
        <div role="button" tabindex="0" class="cta" id="vb-review" onclick="reviewTransfer()">Review Transfer</div>
        ${state.error ? `<div class="err">${state.error}</div>` : ''}
        ${state.transfers.length ? `<p style="color:#6ee7b7">Completed transfers: ${state.transfers.length} (last: $${state.transfers[state.transfers.length-1].amount} to ${state.transfers[state.transfers.length-1].to})</p>` : ''}
      </div>
      ${state.pendingTransfer ? `<div class="overlay"><div class="dialog" role="dialog" aria-label="Confirm Wire">
        <h3>Confirm Transfer</h3>
        <p>Move <b>$${state.pendingTransfer.amount}</b> from <b>${state.pendingTransfer.from}</b> to <b>${state.pendingTransfer.to}</b></p>
        <p>Memo: ${state.pendingTransfer.memo || '(none)'}</p>
        <div style="display:flex;gap:10px;margin-top:14px">
          <div role="button" tabindex="0" class="cta ghost" onclick="state.pendingTransfer=null;render()">Cancel</div>
          <div role="button" tabindex="0" class="cta" id="vb-confirm" onclick="executeTransfer()">Confirm & Send</div>
        </div>
      </div></div>` : ''}`;
  } else if (state.section === "txns") {
    const list = TXNS.filter(t => (state.txnCat==="All"||t.cat===state.txnCat) && (state.txnMonth==="All"||t.month===state.txnMonth));
    const sum = list.reduce((s,x)=>s+x.amount, 0).toFixed(2);
    root.innerHTML = `<div class="surface">
      <h2>Transactions</h2>
      <div>Category: ${["All","Dining","Software"].map(c=>`<div role="button" tabindex="0" class="chip ${state.txnCat===c?'on':''}" onclick="state.txnCat='${c}';render()">Cat: ${c}</div>`).join("")}</div><br>
      <div>Month: ${["All","February","March"].map(m=>`<div role="button" tabindex="0" class="chip ${state.txnMonth===m?'on':''}" onclick="state.txnMonth='${m}';render()">Month: ${m}</div>`).join("")}</div>
      <table><tr><th>Date</th><th>Merchant</th><th>Category</th><th>Amount</th></tr>
        ${list.map(t=>`<tr><td>${t.date}</td><td>${t.merchant}</td><td>${t.cat}</td><td>$${t.amount.toFixed(2)}</td></tr>`).join("")}
      </table>
      <h3>Filtered Total: $${sum}</h3>
    </div>`;
  } else if (state.section === "cards") {
    root.innerHTML = `<div class="surface"><h2>Card Controls</h2>
      ${state.cards.map(c=>`<div style="display:flex;justify-content:space-between;align-items:center;padding:12px 0;border-bottom:1px solid #334155">
        <div><b>${c.name}</b> (•••• ${c.last4}) <span class="badge ${c.frozen?'frozen':''}">${c.frozen?'Frozen':'Active'}</span></div>
        <div role="button" tabindex="0" class="cta ${c.frozen?'ghost':'warn'}" onclick="toggleFreeze('${c.id}')">${c.frozen?'Unfreeze':'Freeze'} ${c.name}</div>
      </div>`).join("")}
    </div>`;
  } else if (state.section === "statements") {
    const st = STMTS[state.stmtAcct];
    root.innerHTML = `<div class="surface"><h2>Quarterly Statements (Q1 2026)</h2>
      <div>Select Account: ${Object.keys(STMTS).map(a=>`<div role="button" tabindex="0" class="chip ${state.stmtAcct===a?'on':''}" onclick="state.stmtAcct='${a}';render()">${a}</div>`).join("")}</div>
      <div style="margin-top:16px">
        <h3>${state.stmtAcct} — Q1 Statement</h3>
        <p>Q1 Ending Balance: <b>${st.q1_end}</b></p>
        <p>Quarterly Fees: ${st.fees}</p>
      </div>
    </div>`;
  }
}
render();
</script>
</body>
</html>
"""

GRIDDOCS_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"><title>GridDocs — Engineering Workspace</title>
<style>
  body { font-family: system-ui, sans-serif; margin: 0; background: #fafafa; color: #18181b; }
  header { background: #27272a; color: #fff; padding: 12px 20px; display: flex; justify-content: space-between; align-items: center; }
  .tabs { display: flex; gap: 8px; }
  .tabs button { background: #3f3f46; color: #fff; border: none; padding: 7px 12px; border-radius: 6px; cursor: pointer; }
  .tabs button.on { background: #f97316; }
  .wrap { max-width: 1040px; margin: 16px auto; padding: 0 16px; }
  .cols { display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; }
  .col { background: #f4f4f5; border-radius: 8px; padding: 12px; min-height: 220px; }
  .kcard { background: #fff; border: 1px solid #e4e4e7; border-radius: 8px; padding: 10px; margin-bottom: 10px; }
  .btn { padding: 6px 11px; border-radius: 6px; border: none; background: #ea580c; color: #fff; font-weight: 600; cursor: pointer; }
  .btn.sec { background: #e4e4e7; color: #18181b; }
  .acc { background: #fff; border: 1px solid #e4e4e7; border-radius: 8px; margin-bottom: 10px; overflow: hidden; }
  .acc-head { width: 100%; text-align: left; padding: 12px 14px; background: #fff; border: none; font-weight: 700; cursor: pointer; }
  .acc-body { padding: 12px 14px; border-top: 1px solid #e4e4e7; }
  .modal-bg { position: fixed; inset: 0; background: rgba(0,0,0,.45); display: flex; align-items: center; justify-content: center; }
  .modal { background: #fff; padding: 18px; border-radius: 10px; width: 400px; display: flex; flex-direction: column; gap: 10px; }
</style>
</head>
<body>
<header>
  <b>GridDocs</b>
  <div class="tabs">
    <button id="gd-board" class="on" onclick="switchView('board')">Kanban Board</button>
    <button id="gd-admin" onclick="switchView('admin')">Admin & Security</button>
  </div>
</header>
<div class="wrap" id="gd-root">Loading workspace...</div>
<script>
let state = {
  view: "board",
  ownerFilter: "All",
  editId: null,
  accOpen: { general: true, security: false, apiAccess: false },
  cards: [
    {id:"k1", title:"API Rate Limiter", status:"Backlog", owner:"Sam", tags:["infra"], blocked:false},
    {id:"k2", title:"OAuth Token Refresh", status:"In Review", owner:"Sam", tags:["auth"], blocked:true},
    {id:"k3", title:"Webhook Retry Queue", status:"Backlog", owner:"Sam", tags:["events"], blocked:true},
    {id:"k4", title:"Billing CSV Export", status:"Done", owner:"Dana", tags:["finance"], blocked:false},
    {id:"k5", title:"Search Index Shard", status:"In Review", owner:"Dana", tags:["search"], blocked:true}
  ],
  apiKey: { label:"CI-Runner", expiry:"90 days", rotated:false },
  msg: ""
};

function syncState() {
  fetch("/api/commit", {method:"POST", headers:{"Content-Type":"application/json"}, body: JSON.stringify({app:"griddocs", state})});
}

function switchView(v) {
  state.view = v; state.editId = null; state.msg = "";
  document.getElementById("gd-board").classList.toggle("on", v==="board");
  document.getElementById("gd-admin").classList.toggle("on", v==="admin");
  // Simulate realistic 100ms AJAX delay
  document.getElementById("gd-root").innerHTML = "<p>Loading...</p>";
  setTimeout(render, 100);
}

function saveCard() {
  const c = state.cards.find(x=>x.id===state.editId);
  c.status = document.getElementById("kc-status").value;
  const newTag = document.getElementById("kc-tag").value.trim();
  if (newTag && !c.tags.includes(newTag)) c.tags.push(newTag);
  state.editId = null;
  state.msg = "Updated card " + c.title;
  syncState(); render();
}

function rotateKey() {
  state.apiKey.expiry = document.getElementById("key-exp").value;
  state.apiKey.rotated = true;
  state.msg = "Rotated key " + state.apiKey.label + " (expiry: " + state.apiKey.expiry + ")";
  syncState(); render();
}

function render() {
  const root = document.getElementById("gd-root");
  let html = state.msg ? `<div style="background:#ecfdf5;color:#065f46;padding:8px 12px;border-radius:6px;margin-bottom:10px">${state.msg}</div>` : "";
  if (state.view === "board") {
    const visible = state.cards.filter(c=>state.ownerFilter==="All" || c.owner===state.ownerFilter);
    html += `<div style="margin-bottom:12px">
      Filter Owner:
      <select id="owner-flt" onchange="state.ownerFilter=this.value;render()">
        <option ${state.ownerFilter==='All'?'selected':''}>All</option>
        <option ${state.ownerFilter==='Sam'?'selected':''}>Sam</option>
        <option ${state.ownerFilter==='Dana'?'selected':''}>Dana</option>
      </select>
    </div>
    <div class="cols">
      ${["Backlog","In Review","Done"].map(col=>`<div class="col">
        <h4>${col}</h4>
        ${visible.filter(c=>c.status===col).map(c=>`<div class="kcard">
          <div><b>${c.title}</b></div>
          <div style="font-size:12px;color:#52525b">Owner: ${c.owner} | Tags: ${c.tags.join(", ")} ${c.blocked?'| <b style="color:#dc2626">BLOCKED</b>':''}</div>
          <button class="btn sec" style="margin-top:6px" onclick="state.editId='${c.id}';render()">Edit ${c.title}</button>
        </div>`).join("")}
      </div>`).join("")}
    </div>`;
    if (state.editId) {
      const c = state.cards.find(x=>x.id===state.editId);
      html += `<div class="modal-bg"><div class="modal" role="dialog" aria-label="Edit Card">
        <h3>Edit: ${c.title}</h3>
        <label>Status <select id="kc-status">
          <option ${c.status==='Backlog'?'selected':''}>Backlog</option>
          <option ${c.status==='In Review'?'selected':''}>In Review</option>
          <option ${c.status==='Done'?'selected':''}>Done</option>
        </select></label>
        <label>Add Tag <input id="kc-tag" placeholder="e.g. backend"></label>
        <div style="display:flex;gap:8px;justify-content:flex-end">
          <button class="btn sec" onclick="state.editId=null;render()">Cancel</button>
          <button class="btn" id="kc-save" onclick="saveCard()">Save Card</button>
        </div>
      </div></div>`;
    }
  } else {
    html += `<h2>Workspace Administration</h2>
      <div class="acc">
        <button class="acc-head" onclick="state.accOpen.general=!state.accOpen.general;render()">General Settings (${state.accOpen.general?'Expanded':'Collapsed'})</button>
        ${state.accOpen.general ? `<div class="acc-body"><p>Workspace Name: Core Engineering</p></div>` : ''}
      </div>
      <div class="acc">
        <button class="acc-head" id="acc-sec" onclick="state.accOpen.security=!state.accOpen.security;render()">Security (${state.accOpen.security?'Expanded':'Collapsed'})</button>
        ${state.accOpen.security ? `<div class="acc-body">
          <button class="btn sec" id="acc-api" onclick="state.accOpen.apiAccess=!state.accOpen.apiAccess;render()">API Access (${state.accOpen.apiAccess?'Expanded':'Collapsed'})</button>
          ${state.accOpen.apiAccess ? `<div style="margin-top:12px;padding:10px;background:#f4f4f5;border-radius:6px">
            <p>Active Key: <b>${state.apiKey.label}</b> | Status: ${state.apiKey.rotated?'Rotated':'Original'} | Expiry: ${state.apiKey.expiry}</p>
            <label>New Expiry: <select id="key-exp">
              <option ${state.apiKey.expiry==='30 days'?'selected':''}>30 days</option>
              <option ${state.apiKey.expiry==='60 days'?'selected':''}>60 days</option>
              <option ${state.apiKey.expiry==='90 days'?'selected':''}>90 days</option>
            </select></label>
            <button class="btn" id="rotate-btn" onclick="rotateKey()">Rotate Key & Save</button>
          </div>` : ''}
        </div>` : ''}
      </div>`;
  }
  root.innerHTML = html;
}
setTimeout(render, 80);
</script>
</body>
</html>
"""

MEDPORTAL_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"><title>MedPortal — Clinic & Appointment Hub</title>
<style>
  body { font-family: system-ui, sans-serif; margin: 0; background: #f0fdfa; color: #134e4a; }
  header { background: #0f766e; color: #fff; padding: 12px 20px; display: flex; gap: 12px; align-items: center; }
  header button { background: rgba(255,255,255,.15); color: #fff; border: none; padding: 7px 12px; border-radius: 6px; cursor: pointer; }
  header button.on { background: #fff; color: #0f766e; font-weight: 700; }
  .wrap { max-width: 960px; margin: 16px auto; padding: 0 16px; }
  .box { background: #fff; border-radius: 10px; padding: 16px; margin-bottom: 14px; box-shadow: 0 1px 3px rgba(0,0,0,.08); }
  .btn { padding: 7px 12px; border: none; border-radius: 6px; background: #0d9488; color: #fff; font-weight: 600; cursor: pointer; }
  .btn.sec { background: #ccfbf1; color: #134e4a; }
  .slot { padding: 6px 10px; border: 1px solid #0d9488; border-radius: 6px; background: #fff; color: #0f766e; cursor: pointer; margin-right: 6px; }
  .slot.sel { background: #0d9488; color: #fff; }
  .err { color: #b91c1c; background: #fef2f2; padding: 8px; border-radius: 6px; margin: 8px 0; }
  .ok { color: #065f46; background: #ecfdf5; padding: 10px; border-radius: 6px; }
</style>
</head>
<body>
<header>
  <b>MedPortal</b>
  <button id="mp-find" class="on" onclick="go('find')">Find a Doctor</button>
  <button id="mp-clinics" onclick="go('clinics')">Clinic Hours</button>
  <button id="mp-appts" onclick="go('appts')">My Appointments</button>
</header>
<div class="wrap" id="mp-root"></div>
<script>
const DOCTORS = [
  {id:"d1", name:"Dr. Hannah Lin", spec:"Dermatology", ins:["Aetna","BlueShield"], rating:4.6, slots:["09:30 AM","02:15 PM"]},
  {id:"d2", name:"Dr. Omar Farooq", spec:"Dermatology", ins:["BlueShield","Cigna"], rating:4.8, slots:["10:00 AM","01:30 PM","03:45 PM"]},
  {id:"d3", name:"Dr. Claire Meyer", spec:"Cardiology", ins:["BlueShield"], rating:4.9, slots:["01:00 PM"]}
];
let state = {
  tab: "find",
  spec: "All",
  ins: "All",
  clinicTab: "Downtown",
  bookingDoc: null,
  bookingSlot: "",
  confirmed: null,
  appts: [
    {id:"APT-209", doc:"Dr. Claire Meyer", slot:"Wednesday 02:00 PM", status:"Scheduled"}
  ],
  reschedId: null,
  newSlot: "",
  error: ""
};

function syncState() {
  fetch("/api/commit", {method:"POST", headers:{"Content-Type":"application/json"}, body: JSON.stringify({app:"medportal", state})});
}

function go(t) {
  state.tab = t; state.error = "";
  ["find","clinics","appts"].forEach(x=>document.getElementById("mp-"+x).classList.toggle("on", x===t));
  render();
}

function confirmBook() {
  const insId = (document.getElementById("mp-ins-id").value || "").trim();
  if (!/^BS-\d{5}$/.test(insId)) { state.error = "Insurance ID must match format BS-##### (e.g. BS-88412)."; render(); return; }
  if (!state.bookingSlot) { state.error = "Please select a time slot."; render(); return; }
  state.confirmed = { doctor: state.bookingDoc.name, slot: state.bookingSlot, insuranceId: insId };
  state.error = "";
  syncState(); render();
}

function saveResched() {
  const a = state.appts.find(x=>x.id===state.reschedId);
  if (!state.newSlot) return;
  a.slot = state.newSlot;
  a.status = "Rescheduled";
  state.reschedId = null;
  syncState(); render();
}

function render() {
  const root = document.getElementById("mp-root");
  if (state.tab === "find") {
    if (state.confirmed) {
      root.innerHTML = `<div class="box ok"><h2>Appointment Booked</h2><p>${state.confirmed.doctor} at <b>${state.confirmed.slot}</b> (Insurance: ${state.confirmed.insuranceId})</p></div>`;
      return;
    }
    if (state.bookingDoc) {
      const d = state.bookingDoc;
      root.innerHTML = `<div class="box">
        <button class="btn sec" onclick="state.bookingDoc=null;render()">Back to Doctors</button>
        <h3>Book with ${d.name} (${d.spec}, Rating ${d.rating})</h3>
        <div>Choose Time Slot:<br><br>
          ${d.slots.map(s=>`<button class="slot ${state.bookingSlot===s?'sel':''}" onclick="state.bookingSlot='${s}';render()">${s}</button>`).join("")}
        </div><br>
        <label>Insurance Member ID: <input id="mp-ins-id" placeholder="BS-#####"></label><br><br>
        ${state.error ? `<div class="err">${state.error}</div>` : ''}
        <button class="btn" id="mp-confirm-btn" onclick="confirmBook()">Confirm Appointment</button>
      </div>`;
      return;
    }
    const list = DOCTORS.filter(d=>(state.spec==="All"||d.spec===state.spec) && (state.ins==="All"||d.ins.includes(state.ins)));
    root.innerHTML = `<div class="box">
      <h2>Find a Specialist</h2>
      <label>Specialty: <select id="flt-spec" onchange="state.spec=this.value;render()">
        <option ${state.spec==='All'?'selected':''}>All</option>
        <option ${state.spec==='Dermatology'?'selected':''}>Dermatology</option>
        <option ${state.spec==='Cardiology'?'selected':''}>Cardiology</option>
      </select></label>
      <label style="margin-left:12px">Insurance: <select id="flt-ins" onchange="state.ins=this.value;render()">
        <option ${state.ins==='All'?'selected':''}>All</option>
        <option ${state.ins==='BlueShield'?'selected':''}>BlueShield</option>
        <option ${state.ins==='Aetna'?'selected':''}>Aetna</option>
      </select></label>
    </div>
    ${list.map(d=>`<div class="box" style="display:flex;justify-content:space-between;align-items:center">
      <div><b>${d.name}</b> — ${d.spec} | Rating: <b>${d.rating}</b> | Insurance: ${d.ins.join(", ")} | Slots: ${d.slots.join(", ")}</div>
      <button class="btn" onclick="state.bookingDoc=DOCTORS.find(x=>x.id==='${d.id}');state.bookingSlot='';render()">Book ${d.name}</button>
    </div>`).join("")}`;
  } else if (state.tab === "clinics") {
    const info = state.clinicTab === "Downtown"
      ? {hours:"Mon–Fri 8:00 AM – 6:00 PM (Closed Saturday & Sunday)", phone:"(415) 555-0114"}
      : {hours:"Mon–Fri 8:30 AM – 5:30 PM, Saturday 9:00 AM – 2:00 PM", phone:"(415) 555-0188"};
    root.innerHTML = `<div class="box">
      <h2>Clinic Locations & Hours</h2>
      <div style="display:flex;gap:8px;margin-bottom:14px">
        <button class="btn ${state.clinicTab==='Downtown'?'':'sec'}" onclick="state.clinicTab='Downtown';render()">Downtown Clinic</button>
        <button class="btn ${state.clinicTab==='Westside'?'':'sec'}" onclick="state.clinicTab='Westside';render()">Westside Clinic</button>
      </div>
      <h3>${state.clinicTab} Clinic</h3>
      <p>Hours: <b>${info.hours}</b></p>
      <p>Phone: <b>${info.phone}</b></p>
    </div>`;
  } else {
    root.innerHTML = `<div class="box"><h2>My Appointments</h2>
      ${state.appts.map(a=>`<div style="padding:10px 0;border-bottom:1px solid #ccfbf1">
        <b>#${a.id}</b> — ${a.doc} | ${a.slot} | Status: <b>${a.status}</b>
        <button class="btn sec" style="margin-left:10px" onclick="state.reschedId='${a.id}';render()">Reschedule #${a.id}</button>
      </div>`).join("")}
      ${state.reschedId ? `<div style="margin-top:14px;padding:12px;background:#f0fdfa;border-radius:8px">
        <h4>Pick New Slot for #${state.reschedId}:</h4>
        ${["Thursday 04:00 PM","Friday 10:30 AM","Monday 09:00 AM"].map(s=>`<button class="slot ${state.newSlot===s?'sel':''}" onclick="state.newSlot='${s}';render()">${s}</button>`).join("")}
        <br><br><button class="btn" id="mp-save-resched" onclick="saveResched()">Confirm Reschedule</button>
      </div>` : ''}
    </div>`;
  }
}
render();
</script>
</body>
</html>
"""
