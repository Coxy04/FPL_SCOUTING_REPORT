// The website's screens. Data: data.json (players, teams, fixtures) and matches.json (every player's match log).
{
const $ = (s, el = document) => el.querySelector(s), $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`);
const POS = ["", "GK", "DEF", "MID", "FWD"], POSN = ["", "goalkeepers", "defenders", "midfielders", "forwards"];
const fx = (x, dp = 1) => x == null || Number.isNaN(x) ? "–" : x.toFixed(dp).replace("-", "−");
const plus = (x, dp = 1) => (x > 0 ? "+" : "") + fx(x, dp);
const big = x => Math.abs(x) >= 1e6 ? fx(x / 1e6, 2) + "m" : Math.abs(x) >= 1e3 ? fx(x / 1e3, 0) + "k" : fx(x, 0);
const SERIES = ["#199e70", "#c98500", "#3987e5", "#d55181"];   // checked for colour-blind separation, in this order
// Generic shirts in club colours, no crests or real kit designs: body, sleeves, then a pattern and its colour.
// Every club must look different at a glance; tests/test_site.py fails if two match.
const KIT = {
  ARS: ["#e0202f", "#ffffff"], AVL: ["#7b1f45", "#9cc5ea"], BOU: ["#d3202c", "#4b5054", "stripes", "#4b5054"], BRE: ["#e0202f", "#4b5054", "stripes", "#ffffff"],
  BHA: ["#1f6fd6", "#1f6fd6", "stripes", "#ffffff"], CHE: ["#2450c8", "#2450c8"], COV: ["#6fbdf0", "#6fbdf0", "stripes", "#ffffff"], CRY: ["#1f55b5", "#1f55b5", "stripes", "#d3202c"],
  EVE: ["#1d3f9e", "#1d3f9e", "sash", "#ffffff"], FUL: ["#f4f4f4", "#f4f4f4", "sash", "#4b5054"], HUL: ["#f0a021", "#4b5054", "stripes", "#4b5054"], IPS: ["#2450c8", "#ffffff"],
  LEE: ["#f4f4f4", "#ffcb1f"], LIV: ["#c4162a", "#c4162a"], MCI: ["#7fc0ee", "#ffffff"], MUN: ["#d3202c", "#4b5054"], NEW: ["#f4f4f4", "#4b5054", "stripes", "#4b5054"],
  NFO: ["#d3202c", "#d3202c", "hoop", "#ffffff"], TOT: ["#f4f4f4", "#2f3f8f"], SUN: ["#e0202f", "#e0202f", "stripes", "#ffffff"],
};
const PATTERN = {stripes: "M14.5 6H18V40H14.5ZM22.2 9H25.8V40H22.2ZM30 6H33.5V40H30Z", sash: "M12 11V20L36 38V29Z", hoop: "M12 17H36V25H12Z"};
let D, T, P = [], byId = new Map(), LOG, C = {};

const shirt = (t, cls = "") => { const [b, s, pat, c] = KIT[T[t].short] || ["#ccc", "#999"]; return `<svg class="kit ${cls}" viewBox="0 0 48 42" aria-hidden="true"><path fill="${s}" stroke="#ffffff52" d="M15 2 2 9l5 11 6-3V9ZM33 2l13 7-5 11-6-3V9Z"/><path fill="${b}" d="M15 2 12 10v30h24V10L33 2c-2 4-5 6-9 6s-7-2-9-6Z"/>${pat ? `<path fill="${c}" d="${PATTERN[pat]}"/>` : ""}<path fill="#0002" d="M24 8c4 0 7-2 9-6l3 8v30H24Z"/></svg>`; };
const flag = p => p.status === "a" ? "" : `<i class="flag ${p.status === "d" ? "doubt" : "out"}" title="${esc(p.news || "Unavailable")}"><span class="sr">${esc(p.news || "Unavailable")}</span></i>`;
const pname = p => `<a href="#player-${p.id}">${esc(p.name)}</a>${flag(p)}`;
const vs = (opp, home) => `${T[opp]?.short ?? "–"} <small>${home ? "H" : "A"}</small>`;   // opponent and venue
const next1 = p => p.next[0]?.[3] ?? 0, next5 = p => p.next.reduce((s, f) => s + f[3], 0);

// ---- Totals over any window of gameweeks, worked out from the match log ----
const cache = {};
function totals(n) {
  if (cache[n]) return cache[n];
  const from = n ? D.last - n : 0, out = new Map(), k = C, add = ["min", "pts", "g", "a", "cs", "gc", "xg", "xa", "xgc", "sv", "bon", "bps", "cbi", "rec", "tk", "dc", "yc", "rc", "st"];
  for (const p of P) {
    const s = {apps: 0}; for (const a of add) s[a] = 0;
    for (const r of LOG[p.id] || []) if (r[k.gw] > from) { s.apps++; for (const a of add) s[a] += r[k[a]]; }
    s.gi = s.g + s.a; s.xgi = s.xg + s.xa; s.ppg = s.apps ? s.pts / s.apps : 0; s.luck = s.g - s.xg; s.val = s.pts / p.price;
    out.set(p.id, s);
  }
  return cache[n] = out;
}
// null means "nothing to judge": a player with no minutes has not kept clean sheets or conceded few goals.
const stat = (p, key, st, per) => { const m = COLS[key], s = st.get(p.id); return m.get ? m.get(p, s) : !s.min && (m.low || (per && m.rate)) ? null : per && m.rate ? s[key] * 90 / s.min : s[key]; };

// key: label, long name, decimals, rate (can be shown per 90), low (lower is better), get
const COLS = {
  f1: {l: "Next GW", t: "Points the algorithm predicts next gameweek", dp: 1, get: next1, hot: 1}, f5: {l: "Next 5", t: "Points the algorithm predicts over the next 5 gameweeks", dp: 1, get: next5, hot: 1},
  haul: {l: "8+ chance", t: "Chance of 8 or more points next gameweek", dp: 0, pct: 1, get: p => (p.haul || 0) * 100, hot: 1}, fv: {l: "Next 5 / £m", t: "Predicted points over 5 gameweeks for each £1m", dp: 2, get: p => next5(p) / p.price, hot: 1},
  price: {l: "Price", t: "Price in £m", dp: 1, get: p => p.price}, own: {l: "Owned", t: "Owned by, % of managers", dp: 1, pct: 1, get: p => p.own},
  pts: {l: "Points", t: "Fantasy points", dp: 0, rate: 1, hot: 1}, ppg: {l: "Pts/game", t: "Points per appearance", dp: 1, hot: 1}, val: {l: "Pts/£m", t: "Points for each £1m of price", dp: 1, hot: 1},
  min: {l: "Mins", t: "Minutes played", dp: 0}, st: {l: "Starts", t: "Starts", dp: 0}, bon: {l: "Bonus", t: "Bonus points", dp: 0, rate: 1, hot: 1}, bps: {l: "BPS", t: "Bonus points system score", dp: 0, rate: 1, hot: 1},
  g: {l: "Goals", t: "Goals", dp: 0, rate: 1, hot: 1}, a: {l: "Assists", t: "Assists", dp: 0, rate: 1, hot: 1}, gi: {l: "G+A", t: "Goals and assists", dp: 0, rate: 1, hot: 1},
  xg: {l: "xG", t: "Expected goals", dp: 2, rate: 1, hot: 1}, xa: {l: "xA", t: "Expected assists", dp: 2, rate: 1, hot: 1}, xgi: {l: "xG+xA", t: "Expected goals and assists", dp: 2, rate: 1, hot: 1}, luck: {l: "G − xG", t: "Goals above or below expected", dp: 2, sign: 1},
  cs: {l: "Clean sheets", t: "Clean sheets", dp: 0, rate: 1, hot: 1}, gc: {l: "Conceded", t: "Goals conceded while playing", dp: 0, rate: 1, low: 1}, xgc: {l: "xG against", t: "Expected goals conceded while playing", dp: 1, rate: 1, low: 1},
  dc: {l: "Def. actions", t: "Defensive contributions", dp: 0, rate: 1, hot: 1}, cbi: {l: "Clear/block/int", t: "Clearances, blocks and interceptions", dp: 0, rate: 1, hot: 1}, tk: {l: "Tackles", t: "Tackles", dp: 0, rate: 1, hot: 1}, rec: {l: "Recoveries", t: "Ball recoveries", dp: 0, rate: 1, hot: 1},
  sv: {l: "Saves", t: "Saves", dp: 0, rate: 1, hot: 1}, yc: {l: "Yellows", t: "Yellow cards", dp: 0, rate: 1, low: 1}, rc: {l: "Reds", t: "Red cards", dp: 0, rate: 1, low: 1},
  net: {l: "Net transfers", t: "Transfers in minus out this gameweek", big: 1, sign: 1, get: p => p.in - p.out}, in: {l: "In", t: "Transfers in this gameweek", big: 1, get: p => p.in}, out: {l: "Out", t: "Transfers out this gameweek", big: 1, get: p => p.out},
  push: {l: "Price move", t: "Progress to the next price change: 100% points to a rise, −100% to a fall", dp: 0, pct: 1, sign: 1, get: p => p.push || 0}, rise: {l: "Since Aug", t: "Price change since the season started, £m", dp: 1, sign: 1, get: p => p.rise},
};
const VIEWS = {
  Forecast: ["f1", "f5", "haul", "fv", "price", "own", "ppg", "min"], Overview: ["pts", "ppg", "val", "price", "own", "g", "a", "bon", "min"],
  Attack: ["g", "xg", "luck", "a", "xa", "gi", "xgi", "pts", "min"], Defence: ["cs", "xgc", "gc", "dc", "cbi", "tk", "rec", "pts", "min"],
  Goalkeeping: ["sv", "cs", "gc", "xgc", "bon", "pts", "ppg", "min"], Market: ["price", "push", "rise", "net", "in", "out", "own", "val"],
};
const show = (k, v, per) => { const m = COLS[k], dp = per && m.rate ? 2 : m.dp; return (m.big ? (m.sign && v > 0 ? "+" : "") + big(v) : m.sign ? plus(v, dp) : fx(v, dp)) + (m.pct ? "%" : ""); };

// ---- Players table ----
let q = {find: "", pos: 0, team: 0, max: 0, mins: 0, win: 0, per: false, view: "Forecast", sort: "f1", dir: -1, n: 40};
try { q = {...q, ...JSON.parse(localStorage.getItem("mvr-players") || "{}"), find: "", n: 40}; if (!VIEWS[q.view]?.includes(q.sort)) q.sort = VIEWS[q.view = VIEWS[q.view] ? q.view : "Forecast"][0]; } catch {}
let picked = [];
const seg = (name, items, on) => `<div class="seg" role="group" aria-label="${name}">${items.map(([v, l]) => `<button data-${name}="${v}" aria-pressed="${v == on}">${l}</button>`).join("")}</div>`;
const drop = (id, label, items, on) => `<label class="drop"><span>${label}</span><select id="${id}">${items.map(([v, l]) => `<option value="${v}"${v == on ? " selected" : ""}>${esc(l)}</option>`).join("")}</select></label>`;
const teamList = () => Object.entries(T).sort((a, b) => a[1].name.localeCompare(b[1].name)).map(([i, t]) => [i, t.name]);

function players() {
  $("#v-players").innerHTML = `<div class="top"><h1 tabindex="-1">Players</h1><p id="count" aria-live="polite"></p></div>
  <div class="tools"><label class="find"><span class="sr">Search players</span><input id="p-find" type="search" placeholder="Name or club" autocomplete="off" value="${esc(q.find)}"></label>${seg("pos", [[0, "All"], [1, "GK"], [2, "DEF"], [3, "MID"], [4, "FWD"]], q.pos)}
  <div class="drops">${drop("p-win", "Period", [[0, "Whole season"], [10, "Last 10"], [6, "Last 6"], [4, "Last 4"], [1, "Last gameweek"]], q.win)}${drop("p-team", "Club", [[0, "All clubs"], ...teamList()], q.team)}${drop("p-max", "Price", [[0, "Any"], ...[4.5, 5, 5.5, 6, 7, 8, 10, 12].map(x => [x, `Up to £${x}m`])], q.max)}${drop("p-min", "Minutes", [[0, "Any"], [90, "90+"], [270, "270+"], [450, "450+"], [900, "900+"]], q.mins)}
  <button id="p-per" class="toggle" aria-pressed="${q.per}">Per 90 mins</button></div></div>
  ${seg("view", Object.keys(VIEWS).map(v => [v, v]), q.view)}<div class="scroll" id="p-table"></div><button id="more" class="more">Show more</button>`;
  rows();
}
function rows() {
  const st = totals(+q.win), cols = VIEWS[q.view], f = q.find.trim().toLowerCase();
  const list = P.filter(p => (f ? p.key.includes(fold(f)) : p.status !== "u") && (!+q.pos || p.pos == q.pos) && (!+q.team || p.team == q.team) && (!+q.max || p.price <= q.max) && st.get(p.id).min >= q.mins);
  const val = new Map(list.map(p => [p.id, stat(p, q.sort, st, q.per) ?? -1e9 * -q.dir]));
  list.sort((a, b) => q.dir * (val.get(a.id) - val.get(b.id)) || next5(b) - next5(a));
  // Shade the best values in each column against everyone in the filtered list.
  const cut = {}; for (const k of cols) if (COLS[k].hot) { const v = list.map(p => stat(p, k, st, q.per)).sort((a, b) => a - b); cut[k] = [v[Math.floor(v.length * .6)], v[v.length - 1]]; }
  $("#count").textContent = `${list.length} player${list.length === 1 ? "" : "s"}`;
  $("#p-table").innerHTML = !list.length ? `<p class="empty">No players match. Try a wider price, club or minutes filter.</p>` : `<table class="grid"><thead><tr><th class="name">Player</th><th class="l">Next</th>${cols.map(k => `<th aria-sort="${k === q.sort ? (q.dir < 0 ? "descending" : "ascending") : "none"}"><button data-sort="${k}" title="${COLS[k].t}">${COLS[k].l}</button></th>`).join("")}<th><span class="sr">Compare</span></th></tr></thead><tbody>${list.slice(0, q.n).map(p =>
    `<tr><th scope="row" class="name"><div>${shirt(p.team)}<span>${pname(p)}<small>${T[p.team].short} · ${POS[p.pos]} · £${fx(p.price)}m</small></span></div></th><td class="l">${p.next[0] ? vs(p.next[0][1], p.next[0][2]) : "–"}</td>${cols.map(k => { const v = stat(p, k, st, q.per), c = cut[k], a = c && v > c[0] && c[1] > c[0] ? .06 + .52 * ((v - c[0]) / (c[1] - c[0])) ** 1.6 : 0; return `<td class="${k === q.sort ? "on" : ""}"${a ? ` style="background:rgba(25,158,112,${a.toFixed(2)})"` : ""}>${show(k, v, q.per)}</td>`; }).join("")}<td><button class="add" data-pick="${p.id}" aria-pressed="${picked.includes(p.id)}" aria-label="Compare ${esc(p.name)}"></button></td></tr>`).join("")}</tbody></table>`;
  $("#more").hidden = list.length <= q.n;
  try { localStorage.setItem("mvr-players", JSON.stringify(q)); } catch {}
}
function tray() {
  const t = $("#tray"); t.hidden = !picked.length || /^#compare/.test(location.hash);
  t.innerHTML = `<div>${picked.map(i => `<button data-pick="${i}" aria-label="Remove ${esc(byId.get(i).name)}">${esc(byId.get(i).name)} ×</button>`).join("")}</div>${picked.length > 1 ? `<a class="go" href="#compare-${picked.join("-")}">Compare ${picked.length}</a>` : `<span>Add one more to compare</span>`}`;
}
function pick(id) {
  picked = picked.includes(id) ? picked.filter(x => x !== id) : [...picked, id].slice(-4);
  $$(`[data-pick]`).forEach(b => b.setAttribute("aria-pressed", picked.includes(+b.dataset.pick))); tray();
}

// ---- One player ----
const PROFILE = {1: ["pts", "sv", "cs", "xgc", "bon"], 2: ["pts", "xgi", "cs", "xgc", "dc", "bon"], 3: ["pts", "xg", "xa", "gi", "dc", "bon"], 4: ["pts", "xg", "xa", "g", "gi", "bon"]};
const METRICS = {pts: ["Points", 0], xgi: ["xG+xA", 2], min: ["Minutes", 0], dc: ["Defensive actions", 0]};
let metric = "pts";
const s450 = p => totals(0).get(p.id).min >= 450;
function rank(p, key) {
  const st = totals(0), pool = P.filter(x => x.pos === p.pos && st.get(x.id).min >= 450), v = stat(p, key, st, true), low = COLS[key].low;
  const under = pool.filter(x => { const o = stat(x, key, st, true); return low ? o > v : o < v; }).length;
  return {v, pc: pool.length ? Math.round(100 * under / Math.max(1, pool.length - (s450(p) ? 1 : 0))) : 0, n: pool.length};
}
function bars(p) {
  const log = LOG[p.id] || [], val = r => metric === "xgi" ? r[C.xg] + r[C.xa] : r[C[metric]], dp = METRICS[metric][1];
  const past = [...Array(D.last)].map((_, i) => { const rs = log.filter(r => r[C.gw] === i + 1); return {gw: i + 1, v: rs.length ? rs.reduce((s, r) => s + val(r), 0) : null, tip: rs.length ? rs.map(r => `${T[r[C.opp]].name} ${r[C.home] ? "home" : "away"}, ${r[C.gf]}–${r[C.ga]}`).join("; ") : "Did not play"}; });
  const ahead = metric === "pts" ? p.next.map(f => ({gw: f[0], v: f[3], next: 1, tip: `${T[f[1]]?.name} ${f[2] ? "home" : "away"}. Likely range ${fx(f[4])} to ${fx(f[5])}`})) : [];
  const all = [...past, ...ahead], top = Math.max(metric === "min" ? 90 : 1, ...all.map(x => x.v || 0));
  return `<p class="read" id="read" aria-live="polite">${metric === "pts" ? "Solid bars are points scored; outlined bars are the algorithm's forecast." : `${METRICS[metric][0]} in each gameweek.`} Point to or tap a bar for detail.</p>
  <div class="bars">${all.map(x => `<button class="${x.next ? "next" : ""}${x.v == null ? " none" : ""}" data-tip="Gameweek ${x.gw}: ${x.v == null ? "" : fx(x.v, x.next ? 1 : dp) + (metric === "pts" ? (x.next ? " predicted. " : " points. ") : `, ${METRICS[metric][0].toLowerCase()}. `)}${esc(x.tip)}"><b>${x.v == null ? "" : fx(x.v, x.next ? 1 : dp)}</b><i style="height:${100 * Math.max(0, x.v || 0) / top}%"></i><span>${x.gw}</span></button>`).join("")}</div>`;
}
function player(id) {
  const p = byId.get(id), el = $("#v-player"); if (!p) return go("players");
  const s = totals(0).get(id), form = totals(4).get(id), jobs = [[p.pen, "penalties"], [p.fk, "free kicks"], [p.cor, "corners"]].filter(x => x[0] && x[0] <= 2).map(x => (x[0] === 1 ? "First" : "Second") + " choice for " + x[1]);
  const log = [...(LOG[id] || [])].reverse(), back = p.pos <= 2, mc = p.pos === 1 ? ["sv", "gc", "xgc", "bon"] : back ? ["g", "a", "xg", "xa", "cs", "dc", "bon"] : ["g", "a", "xg", "xa", "dc", "bon"];
  const key = [["Next gameweek", fx(next1(p)), "predicted"], ["Next 5", fx(next5(p)), "predicted"], ["Season", s.pts, `points, ${fx(s.ppg)} a game`], ["Last 4", form.pts, "points"], ["Price", "£" + fx(p.price) + "m", p.rise ? plus(p.rise) + "m since August" : "same as August"], ["Owned", fx(p.own) + "%", `${plus((p.in - p.out) / 1e3, 0)}k this week`]];
  el.innerHTML = `<a class="back" href="#players">All players</a><div class="phead">${shirt(p.team, "xl")}<div><h1 tabindex="-1">${esc(p.name)}</h1><p><a href="#team-${T[p.team].short.toLowerCase()}">${esc(T[p.team].name)}</a> ${POS[p.pos]}${p.full !== p.name ? ` · ${esc(p.full)}` : ""}</p></div><button class="toggle" data-pick="${id}" aria-pressed="${picked.includes(id)}">Compare</button></div>
  ${p.news ? `<p class="news ${p.status === "d" ? "doubt" : "out"}">${esc(p.news)}</p>` : ""}
  <dl class="keys">${key.map(([a, b, c]) => `<div><dt>${a}</dt><dd><b>${b}</b><small>${c}</small></dd></div>`).join("")}</dl>
  <section class="card"><div class="row"><h2>Gameweek by gameweek</h2>${seg("metric", Object.entries(METRICS).map(([k, v]) => [k, v[0]]), metric)}</div><div id="chart">${bars(p)}</div></section>
  <div class="cols"><section class="card"><h2>Against other ${POSN[p.pos]}</h2>${s.min < 450 ? `<p class="soft">He has played ${s.min} minutes. We compare players once they reach 450.</p>` : `<ul class="pc">${PROFILE[p.pos].map(k => { const r = rank(p, k); return `<li><span>${COLS[k].l}</span><div><i style="width:${r.pc}%"></i></div><b>${fx(r.v, 2)}</b><small>better than ${r.pc}%</small></li>`; }).join("")}</ul><p class="soft">All per 90 minutes, against the ${rank(p, "pts").n} ${POSN[p.pos]} with 450 minutes or more.</p>`}${jobs.length ? `<p>${jobs.join(". ")}.</p>` : ""}</section>
  <section class="card"><h2>Why the algorithm says ${fx(next1(p))}</h2>${p.why.length ? `<ul class="why">${p.why.map(([n, v]) => { const w = 50 * Math.abs(v) / Math.max(...p.why.map(x => Math.abs(x[1]))); return `<li><span>${esc(n)}</span><div><i class="${v < 0 ? "neg" : ""}" style="${v < 0 ? "right" : "left"}:50%;width:${w}%"></i></div><b>${plus(v)}</b></li>`; }).join("")}</ul><p class="soft">The five biggest pushes, in points, up or down from a typical ${POSN[p.pos].slice(0, -1)}. Other signals make up the rest.</p>` : `<p class="soft">No forecast this week.</p>`}</section></div>
  <section class="card"><h2>Match log</h2>${log.length ? `<div class="scroll"><table class="grid tight"><thead><tr><th class="name">Match</th><th>Result</th><th>Points</th><th>Mins</th>${mc.map(k => `<th title="${COLS[k].t}">${COLS[k].l}</th>`).join("")}</tr></thead><tbody>${log.map(r => `<tr><th scope="row" class="name"><small>GW${r[0]}</small> ${vs(r[1], r[2])}</th><td>${r[3]}–${r[4]}</td><td class="on">${r[C.pts]}</td><td>${r[C.min]}</td>${mc.map(k => `<td>${fx(r[C[k]], /^x/.test(k) ? 2 : 0)}</td>`).join("")}</tr>`).join("")}</tbody></table></div>` : `<p class="soft">No minutes yet this season.</p>`}</section>`;
}

// ---- Compare ----
function compare(ids) {
  picked = [...new Set(ids)].filter(i => byId.has(i)).slice(0, 4); const el = $("#v-compare"), ps = picked.map(i => byId.get(i)), st = totals(0);
  const sets = [["Forecast", ["f1", "f5", "haul", "fv"]], ["Season", ["pts", "ppg", "val", "min", "bon"]], ["Attack per 90", ["g", "xg", "a", "xa", "xgi"], 1], ["Defence per 90", ["cs", "xgc", "dc"], 1], ["Market", ["price", "own", "push"]]];
  el.innerHTML = `<a class="back" href="#players">All players</a><div class="top"><h1 tabindex="-1">Compare players</h1><button class="toggle" data-open="add">Add a player</button></div>${ps.length < 1 ? `<p class="empty">Add two to four players to see them side by side.</p>` : `
  <section class="card"><h2>Points through the season</h2><div class="line" id="line"></div></section>
  <div class="scroll"><table class="grid cmp"><thead><tr><th class="name"></th>${ps.map((p, i) => `<th><div>${shirt(p.team)}<a href="#player-${p.id}">${esc(p.name)}</a><i style="background:${SERIES[i]}"></i><button data-drop="${p.id}" aria-label="Remove ${esc(p.name)}">Remove</button></div></th>`).join("")}</tr></thead>${sets.map(([h, keys, per]) => `<tbody><tr class="set"><th class="name" scope="rowgroup">${h}</th>${ps.map(() => "<td></td>").join("")}</tr>${keys.map(k => { const v = ps.map(p => stat(p, k, st, per)), m = COLS[k], real = v.filter(x => x != null), best = m.low ? Math.min(...real) : Math.max(...real), mark = (m.hot || m.low) && ps.length > 1 && new Set(v).size > 1; return `<tr><th scope="row" class="name" title="${m.t}">${m.l}</th>${v.map(x => `<td class="${mark && x === best ? "best" : ""}">${show(k, x, per)}</td>`).join("")}</tr>`; }).join("")}</tbody>`).join("")}</table></div>`}`;
  line(ps);
}
function line(ps) {
  const el = $("#line"); if (!el || !ps.length) return;
  const w = el.clientWidth || 600, h = 260, L = 34, R = w < 560 ? 98 : 120, n = D.last;
  const data = ps.map(p => { let t = 0; return [...Array(n)].map((_, i) => t += (LOG[p.id] || []).filter(r => r[0] === i + 1).reduce((s, r) => s + r[C.pts], 0)); });
  const top = Math.max(20, ...data.flat()), x = i => L + (w - L - R) * i / Math.max(1, n - 1), y = v => 12 + (h - 40) * (1 - v / top);
  const ends = data.map((d, i) => ({i, y: y(d[n - 1])})).sort((a, b) => a.y - b.y); ends.forEach((e, j) => { if (j) e.y = Math.max(e.y, ends[j - 1].y + 17); });
  const step = top > 120 ? 50 : 20, ticks = [...Array(Math.floor(top / step) + 1)].map((_, i) => i * step);
  el.innerHTML = `<svg width="${w}" height="${h}" role="img" aria-label="Running points total: ${ps.map((p, i) => `${esc(p.name)} ${data[i][n - 1]}`).join(", ")}">${ticks.map(t => `<path d="M${L} ${y(t)}H${w - R}" stroke="#ffffff14"/><text x="${L - 8}" y="${y(t) + 4}" text-anchor="end">${t}</text>`).join("")}${[1, Math.ceil(n / 2), n].map(g => `<text x="${x(g - 1)}" y="${h - 6}" text-anchor="middle">GW${g}</text>`).join("")}${data.map((d, i) => `<path d="M${d.map((v, j) => `${x(j)} ${y(v)}`).join("L")}" fill="none" stroke="${SERIES[i]}" stroke-width="2.5" stroke-linejoin="round"/><circle cx="${x(n - 1)}" cy="${y(d[n - 1])}" r="4.5" fill="${SERIES[i]}"/>`).join("")}${ends.map(e => `<text class="end" x="${x(n - 1) + 10}" y="${e.y + 5}">${esc(ps[e.i].name)} ${data[e.i][n - 1]}</text>`).join("")}<path id="cross" stroke="#ffffff55" d=""/></svg><p class="read" id="lread">Point to or tap the chart to read any gameweek.</p>`;
  el.onpointermove = el.onpointerdown = e => { const g = Math.max(0, Math.min(n - 1, Math.round((e.clientX - el.getBoundingClientRect().left - L) / (w - L - R) * (n - 1)))); $("#cross").setAttribute("d", `M${x(g)} 8V${h - 26}`); $("#lread").textContent = `After gameweek ${g + 1}: ${ps.map((p, i) => `${p.name} ${data[i][g]}`).join(", ")}`; };
}

// ---- Teams ----
let tq = {win: 0, sort: "pts", dir: -1};
function teamStats(win) {
  const from = win ? D.last - win : 0, out = {};
  for (const id in T) out[id] = {id, p: 0, w: 0, d: 0, l: 0, gf: 0, ga: 0, xg: 0, xga: 0, cs: 0, pts: 0, form: []};
  for (const r of D.results) if (r[0] > from) { const t = out[r[1]]; t.p++; t.gf += r[4]; t.ga += r[5]; t.xg += r[6]; t.xga += r[7]; t.cs += r[5] === 0; const o = r[4] > r[5] ? "w" : r[4] === r[5] ? "d" : "l"; t[o]++; t.pts += o === "w" ? 3 : o === "d" ? 1 : 0; t.form.push([r[0], o, r]); }
  for (const id in out) { const t = out[id]; t.gd = t.gf - t.ga; t.xgm = t.p ? t.xg / t.p : 0; t.xgam = t.p ? t.xga / t.p : 0; t.xgd = t.xg - t.xga; t.form.sort((a, b) => a[0] - b[0]); const f = ahead(id); t.nx = f.reduce((s, m) => s + m.xg, 0) / (f.length || 1); t.ncs = 100 * f.reduce((s, m) => s + m.cs, 0) / (f.length || 1); }
  return out;
}
const ahead = id => D.fixtures.filter(f => f[1] == id || f[2] == id).map(f => { const h = f[1] == id; return {gw: f[0], opp: h ? f[2] : f[1], home: h, xg: h ? f[4] : f[5], xga: h ? f[5] : f[4], cs: h ? f[9] : f[10], win: h ? f[6] : f[8], draw: f[7]}; });
const TC = {p: ["Played", 0], w: ["Won", 0], d: ["Drawn", 0], l: ["Lost", 0], gd: ["Goal diff.", 0, 1], pts: ["Points", 0], xgm: ["xG/match", 2], xgam: ["xG against", 2], xgd: ["xG diff.", 1, 1], cs: ["Clean sheets", 0], nx: ["Next 5 xG", 2], ncs: ["Next 5 CS", 0, 0, 1]};
function teams() {
  $("#v-teams").innerHTML = `<div class="top"><h1 tabindex="-1">Teams</h1>${seg("twin", [[0, "Season"], [10, "Last 10"], [6, "Last 6"], [4, "Last 4"]], tq.win)}</div><section class="card"><h2>Who creates, who concedes</h2><p class="soft">Expected goals per match. The best teams are top right: they create plenty and allow little.</p><div id="map"></div></section><div class="scroll" id="t-table"></div><p class="soft">Next 5 xG is the goals we expect each match, and Next 5 CS the average clean-sheet chance, over the next five gameweeks.</p>`;
  teamRows(); map();
}
function teamRows() {
  const list = Object.values(teamStats(tq.win)).sort((a, b) => tq.dir * (a[tq.sort] - b[tq.sort]) || b.gd - a.gd || b.gf - a.gf);
  $("#t-table").innerHTML = `<table class="grid"><thead><tr><th class="name">Team</th>${Object.entries(TC).map(([k, c]) => `<th aria-sort="${k === tq.sort ? (tq.dir < 0 ? "descending" : "ascending") : "none"}"><button data-tsort="${k}">${c[0]}</button></th>`).join("")}<th class="l">Form</th></tr></thead><tbody>${list.map((t, i) => `<tr><th scope="row" class="name"><div><em>${i + 1}</em>${shirt(t.id)}<a href="#team-${T[t.id].short.toLowerCase()}">${esc(T[t.id].name)}</a></div></th>${Object.entries(TC).map(([k, c]) => `<td class="${k === tq.sort ? "on" : ""}">${c[2] ? plus(t[k], c[1]) : fx(t[k], c[1])}${c[3] ? "%" : ""}</td>`).join("")}<td class="l form">${t.form.slice(-5).map(f => `<i class="${f[1]}">${f[1].toUpperCase()}</i>`).join("")}</td></tr>`).join("")}</tbody></table>`;
}
function map() {
  const el = $("#map"); if (!el) return; const list = Object.values(teamStats(tq.win)), w = el.clientWidth || 700, h = w < 500 ? 440 : Math.min(460, Math.max(330, w * .55)), L = 40, B = 38, pad = .08;
  const xs = list.map(t => t.xgm), ys = list.map(t => t.xgam), x0 = Math.min(...xs) - pad, x1 = Math.max(...xs) + pad, y0 = Math.min(...ys) - pad, y1 = Math.max(...ys) + pad;
  const x = v => L + (w - L - 26) * (v - x0) / (x1 - x0), y = v => 10 + (h - B - 16) * (v - y0) / (y1 - y0), avg = a => a.reduce((s, v) => s + v, 0) / a.length;
  const placed = [], pts = list.map(t => ({t, x: x(t.xgm), y: y(t.xgam)})).sort((a, b) => a.y - b.y);
  const lab = pts.map(p => { const c = [[0, -17], [0, 29], [30, 5], [-30, 5], [24, -11], [-24, -11], [24, 22], [-24, 22], [0, -29], [0, 41]].map(([a, b]) => [p.x + a, p.y + b]).find(([a, b]) => a > L + 12 && a < w - 14 && b > 8 && b < h - B && !placed.some(o => Math.abs(o[0] - a) < 34 && Math.abs(o[1] - b) < 14) && !pts.some(o => o !== p && Math.abs(o.x - a) < 26 && Math.abs(o.y + 4 - b) < 18)) || [p.x, p.y - 17]; placed.push(c); return c; });
  el.innerHTML = `<svg width="${w}" height="${h}" role="img" aria-label="Expected goals for and against per match, by team. The table below has every number."><path d="M${x(avg(xs))} 6V${h - B}M${L} ${y(avg(ys))}H${w - 10}" stroke="#ffffff26" stroke-dasharray="3 5"/><text x="${w - 12}" y="${h - 8}" text-anchor="end">Creates more →</text><text transform="translate(16 ${h - B}) rotate(-90)">Concedes less →</text>${pts.map((p, i) => `<a href="#team-${T[p.t.id].short.toLowerCase()}" aria-label="${esc(T[p.t.id].name)}: ${fx(p.t.xgm, 2)} for, ${fx(p.t.xgam, 2)} against"><title>${esc(T[p.t.id].name)}: ${fx(p.t.xgm, 2)} for, ${fx(p.t.xgam, 2)} against</title><circle cx="${p.x}" cy="${p.y}" r="20" fill="transparent"/><g transform="translate(${p.x - 12} ${p.y - 10.5}) scale(.5)">${shirt(p.t.id).replace(/^<svg[^>]*>|<\/svg>$/g, "")}</g><text class="end" x="${lab[i][0]}" y="${lab[i][1]}" text-anchor="middle">${T[p.t.id].short}</text></a>`).join("")}</svg>`;
}
function team(code) {
  const id = Object.keys(T).find(i => T[i].short.toLowerCase() === code); if (!id) return go("teams");
  const all = Object.values(teamStats(0)), t = all.find(x => x.id === id), place = (k, low) => 1 + all.filter(x => low ? x[k] < t[k] : x[k] > t[k]).length, st = totals(0);
  const table = [...all].sort((a, b) => b.pts - a.pts || b.gd - a.gd || b.gf - a.gf).findIndex(x => x.id === id) + 1;
  const squad = P.filter(p => p.team == id && p.status !== "u").sort((a, b) => next5(b) - next5(a)), res = [...t.form].reverse();
  const keys = [["League position", table, `${t.pts} points`], ["Goals for", t.gf, `${fx(t.xg)} expected`], ["Goals against", t.ga, `${fx(t.xga)} expected`], ["Attack rank", place("xgm"), `${fx(t.xgm, 2)} xG a match`], ["Defence rank", place("xgam", 1), `${fx(t.xgam, 2)} xG allowed`], ["Clean sheets", t.cs, `in ${t.p} matches`]];
  $("#v-team").innerHTML = `<a class="back" href="#teams">All teams</a><div class="phead">${shirt(id, "xl")}<div><h1 tabindex="-1">${esc(T[id].name)}</h1><p class="form">${t.form.slice(-6).map(f => `<i class="${f[1]}">${f[1].toUpperCase()}</i>`).join("")}</p></div></div><dl class="keys">${keys.map(([a, b, c]) => `<div><dt>${a}</dt><dd><b>${b}</b><small>${c}</small></dd></div>`).join("")}</dl>
  <div class="cols"><section class="card"><h2>Next five</h2><div class="scroll"><table class="grid tight"><thead><tr><th class="name">Match</th><th>Goals for</th><th>Against</th><th>Clean sheet</th><th>Win</th></tr></thead><tbody>${ahead(id).map(f => `<tr><th scope="row" class="name"><small>GW${f.gw}</small> ${vs(f.opp, f.home)}</th><td>${fx(f.xg)}</td><td>${fx(f.xga)}</td><td>${fx(100 * f.cs, 0)}%</td><td>${fx(100 * f.win, 0)}%</td></tr>`).join("")}</tbody></table></div><p class="soft">Forecasts from our match model.</p></section>
  <section class="card"><h2>Recent results</h2><div class="scroll"><table class="grid tight"><thead><tr><th class="name">Match</th><th>Score</th><th>xG for</th><th>xG against</th></tr></thead><tbody>${res.slice(0, 6).map(([gw, o, r]) => `<tr><th scope="row" class="name"><small>GW${gw}</small> ${vs(r[2], r[3])}</th><td class="form"><i class="${o}">${r[4]}–${r[5]}</i></td><td>${fx(r[6])}</td><td>${fx(r[7])}</td></tr>`).join("")}</tbody></table></div></section></div>
  <section class="card"><h2>Squad, best forecast first</h2><div class="scroll"><table class="grid tight"><thead><tr><th class="name">Player</th>${["price", "f1", "f5", "pts", "ppg", "xgi", "min", "own"].map(k => `<th title="${COLS[k].t}">${COLS[k].l}</th>`).join("")}</tr></thead><tbody>${squad.map(p => `<tr><th scope="row" class="name"><div><span>${pname(p)}<small>${POS[p.pos]}</small></span></div></th>${["price", "f1", "f5", "pts", "ppg", "xgi", "min", "own"].map(k => `<td>${show(k, stat(p, k, st))}</td>`).join("")}</tr>`).join("")}</tbody></table></div></section>`;
}

// ---- Fixtures ----
let fq = {tab: "ticker", side: "attack", gw: 0};
function fixtures() {
  fq.gw = fq.gw || D.next;
  $("#v-fixtures").innerHTML = `<div class="top"><h1 tabindex="-1">Fixtures</h1>${seg("ftab", [["ticker", "Fixture run"], ["matches", "Match forecasts"]], fq.tab)}</div><div id="f-body"></div>`; fbody();
}
const shade = z => z >= 0 ? `rgba(25,158,112,${(.08 + .72 * Math.min(1, z)).toFixed(2)})` : `rgba(200,62,110,${(.08 + .62 * Math.min(1, -z)).toFixed(2)})`;
function fbody() {
  const el = $("#f-body"), gws = [...new Set(D.fixtures.map(f => f[0]))].sort((a, b) => a - b);
  if (fq.tab === "ticker") {
    const atk = fq.side === "attack", val = m => atk ? m.xg : 100 * m.cs, every = Object.keys(T).flatMap(i => ahead(i).map(val)), mean = every.reduce((s, v) => s + v, 0) / every.length, hi = Math.max(...every) - mean, lo = mean - Math.min(...every);
    const list = Object.keys(T).map(i => ({i, f: ahead(i)})).map(t => ({...t, avg: t.f.reduce((s, m) => s + val(m), 0) / (t.f.length || 1)})).sort((a, b) => b.avg - a.avg);
    el.innerHTML = `<div class="tools">${seg("side", [["attack", "For attackers"], ["defence", "For defenders"]], fq.side)}<p class="soft">${atk ? "Goals we expect the team to score." : "Chance the team keeps a clean sheet."} Green is better than average, pink is worse. Easiest run first.</p></div><div class="scroll"><table class="grid tick"><thead><tr><th class="name">Team</th>${gws.map(g => `<th>GW${g}</th>`).join("")}<th>Average</th></tr></thead><tbody>${list.map(t => `<tr><th scope="row" class="name"><div>${shirt(t.i)}<a href="#team-${T[t.i].short.toLowerCase()}"><span class="wide">${esc(T[t.i].name)}</span><span class="slim">${T[t.i].short}</span></a></div></th>${gws.map(g => { const m = t.f.filter(x => x.gw === g); return `<td>${m.length ? m.map(x => `<span class="cell" style="background:${shade((val(x) - mean) / (val(x) > mean ? hi : lo))}"><span>${vs(x.opp, x.home)}</span><b>${atk ? fx(x.xg) : fx(100 * x.cs, 0) + "%"}</b></span>`).join("") : "No match"}</td>`; }).join("")}<td class="on">${atk ? fx(t.avg, 2) : fx(t.avg, 0) + "%"}</td></tr>`).join("")}</tbody></table></div>`;
  } else {
    const list = D.fixtures.filter(f => f[0] == fq.gw), day = f => new Date(f[3]).toLocaleString("en-GB", {timeZone: "Europe/London", weekday: "short", day: "numeric", month: "short", hour: "2-digit", minute: "2-digit"});
    el.innerHTML = `${seg("gw", gws.map(g => [g, "GW" + g]), fq.gw)}<ul class="ties">${list.map(f => `<li><time>${day(f)}</time><div class="tie"><a href="#team-${T[f[1]].short.toLowerCase()}">${esc(T[f[1]].name)} ${shirt(f[1])}</a><b>${fx(f[4])} – ${fx(f[5])}</b><a href="#team-${T[f[2]].short.toLowerCase()}">${shirt(f[2])} ${esc(T[f[2]].name)}</a></div><div class="split"><i style="flex:${f[6]}">${fx(100 * f[6], 0)}%</i><i class="dr" style="flex:${f[7]}">${fx(100 * f[7], 0)}%</i><i class="aw" style="flex:${f[8]}">${fx(100 * f[8], 0)}%</i></div><small>Clean sheet: ${T[f[1]].short} ${fx(100 * f[9], 0)}%, ${T[f[2]].short} ${fx(100 * f[10], 0)}%</small></li>`).join("")}</ul><p class="soft">Expected goals, then the chance of a home win, draw and away win. UK times.</p>`;
  }
}

// ---- Picks: what the model would do, and help with a decision ----
let duo = null, by = "f1";
const boss = () => byId.get(+$(".turf .cap [data-id]").dataset.id);
const spot = (p, v, s) => `<li><a href="#player-${p.id}">${shirt(p.team)}<span>${esc(p.name)}<small>${s}</small></span><b>${v}</b></a></li>`;
const where = p => p.next[0] ? `${T[p.next[0][1]].name}, ${p.next[0][2] ? "home" : "away"}` : "No match";
function advice() {
  const [a, b] = duo.map(i => byId.get(i)), one = next1(a) - next1(b), five = next5(a) - next5(b), w = one >= 0 ? a : b, l = w === a ? b : a, far = five >= 0 ? a : b;
  const near = Math.abs(one) < .3, out = duo.map(i => byId.get(i)).filter(p => p.status !== "a");
  const say = a === b ? "Choose two different players." : near ? `<b>Very close this week.</b> ${esc(far.name)} has the better next five, by ${fx(Math.abs(five))} points.` : `<b>Go with ${esc(w.name)}.</b> The algorithm expects ${fx(Math.abs(one))} more points this week${far === w ? `, and ${fx(Math.abs(five))} more over the next five` : `, but ${esc(l.name)} is ${fx(Math.abs(five))} ahead over the next five`}.`;
  const top = Math.max(next1(a), next1(b), 1);
  $("#k-help").innerHTML = `<h2>Help me choose</h2><p class="soft">Stuck between two players? Tap a name to change it.</p><ul class="versus">${[a, b].map((p, i) => `<li><button data-open="slot${i}" aria-label="Change ${esc(p.name)}">${shirt(p.team)}<span>${esc(p.name)}<small>£${fx(p.price)}m, ${where(p)}</small></span></button><b>${fx(next1(p))}</b><div><i style="width:${100 * next1(p) / top}%;background:var(--${p === w || near ? "model" : "mute"})"></i></div></li>`).join("")}</ul><p class="say" aria-live="polite">${say}</p>${out.map(p => `<p class="soft">${esc(p.name)}: ${esc(p.news || "unavailable")}</p>`).join("")}${a === b ? "" : `<a class="deep" href="#compare-${a.id}-${b.id}">Compare every stat</a>`}`;
}
function best() {
  const m = COLS[by];
  $("#k-best").innerHTML = [1, 2, 3, 4].map(pos => `<section class="card"><h3>${POSN[pos][0].toUpperCase() + POSN[pos].slice(1)}</h3><ol class="list">${P.filter(p => p.pos === pos && p.status === "a").sort((a, b) => m.get(b) - m.get(a)).slice(0, 5).map(p => spot(p, fx(m.get(p), m.dp), `£${fx(p.price)}m, ${where(p)}`)).join("")}</ol></section>`).join("");
}
function picks() {
  const c = boss(), rank = P.filter(p => p.status === "a").sort((a, b) => next1(b) - next1(a)).slice(0, 4), list = rank.includes(c) ? rank : [c, ...rank.slice(0, 3)];
  duo ??= list.filter(p => p !== c).slice(0, 2).map(p => p.id);
  $("#k-live").innerHTML = `<div class="cols"><section class="card"><div class="row"><h2>Captain ${esc(c.name)}</h2></div><p class="soft">Forecast once doubled, with the chance of 8 or more points before doubling.</p><ol class="list">${list.map(p => spot(p, fx(2 * next1(p)), `${p === c ? "Our pick, " : ""}${fx(100 * (p.haul || 0), 0)}% chance of 8+`)).join("")}</ol></section><section class="card" id="k-help"></section></div>
  <div class="row mid"><h2>Best picks by position</h2>${seg("best", [["f1", "This week"], ["f5", "Next 5"], ["fv", "Value"]], by)}</div><p class="soft" id="k-note"></p><div class="lists" id="k-best"></div>`;
  advice(); best(); note();
}
const note = () => { $("#k-note").textContent = {f1: "Points the algorithm expects this gameweek.", f5: "Points the algorithm expects over the next five gameweeks: the best guide for a transfer.", fv: "Expected points over the next five gameweeks for each £1m."}[by]; };
function tick() {
  const c = $("#clock"), s = Math.floor((Date.parse(c.dataset.at) - Date.now()) / 1000);
  if (s <= 0) { c.innerHTML = "Locked<small>score to follow</small>"; c.previousElementSibling.textContent = "Picks for this week"; return; }
  const d = Math.floor(s / 86400), h = Math.floor(s / 3600) % 24, m = Math.floor(s / 60) % 60, two = x => String(x).padStart(2, "0");
  c.innerHTML = `${d ? `${d}d ${h}h ${two(m)}m` : `${h}h ${two(m)}m ${two(s % 60)}s`}<small>${c.dataset.when ??= c.textContent}</small>`;
  setTimeout(tick, 1000);
}

// ---- Home lists ----
function home() {
  const st = totals(4), live = P.filter(p => p.status === "a");
  const top = (f, n = 5) => [...live].sort((a, b) => f(b) - f(a)).slice(0, n);
  const item = (p, v, s) => `<li><a href="#player-${p.id}">${shirt(p.team)}<span>${esc(p.name)}<small>${s}</small></span><b>${v}</b></a></li>`;
  const run = Object.keys(T).map(i => ({i, a: ahead(i).reduce((s, m) => s + m.xg, 0) / (ahead(i).length || 1)})).sort((a, b) => b.a - a.a).slice(0, 5);
  const up = [...P].filter(p => p.push >= 100 && p.status !== "u").sort((a, b) => b.push - a.push).slice(0, 5), down = [...P].filter(p => p.push <= -100 && p.status !== "u").sort((a, b) => a.push - b.push).slice(0, 5);
  const box = (h, body, link, label) => `<section class="card"><div class="row"><h2>${h}</h2><a href="#${link}">${label}</a></div>${body}</section>`;
  $("#lists").innerHTML = box("Top forecasts", `<ol class="list">${top(next1).map(p => item(p, fx(next1(p)), `${T[p.next[0][1]].name}, ${p.next[0][2] ? "home" : "away"}`)).join("")}</ol>`, "players", "All players")
    + box("In form, last 4", `<ol class="list">${top(p => st.get(p.id).pts).map(p => item(p, st.get(p.id).pts, `${fx(st.get(p.id).xgi)} xG+xA`)).join("")}</ol>`, "players", "All players")
    + box("Best run of fixtures", `<ol class="list">${run.map(t => `<li><a href="#team-${T[t.i].short.toLowerCase()}">${shirt(t.i)}<span>${esc(T[t.i].name)}<small>${ahead(t.i).slice(0, 5).map(m => T[m.opp].short).join(", ")}</small></span><b>${fx(t.a, 2)}</b></a></li>`).join("")}</ol>`, "fixtures", "All fixtures")
    + box("Price changes due", `<ol class="list">${[...up.slice(0, 3).map(p => item(p, "Rise", `£${fx(p.price)}m, ${big(p.in - p.out)} net in`)), ...down.slice(0, 2).map(p => item(p, "Fall", `£${fx(p.price)}m, ${big(p.out - p.in)} net out`))].join("") || "<li>None due.</li>"}</ol>`, "players", "All players");
  $$(".turf [data-id]").forEach(a => { const p = byId.get(+a.dataset.id), k = p && $(".shirt svg:not(.kit)", a); if (k) k.outerHTML = shirt(p.team); });
}

// ---- Search ----
const fold = s => s.normalize("NFD").replace(/[\u0300-\u036f]/g, "").replace(/ø/gi, "o").replace(/ß/g, "ss").toLowerCase();
let adding = false, slot = null;
function hunt() {
  const f = fold($("#s-in").value.trim()), hit = (s) => { const i = s.indexOf(f); return i < 0 ? 9 : i === 0 || s[i - 1] === " " || s[i - 1] === "." ? 0 : 1; };
  const ps = P.filter(p => p.key.includes(f) && (f || p.status !== "u")).sort((a, b) => hit(fold(a.name)) - hit(fold(b.name)) || (a.status === "u") - (b.status === "u") || next5(b) - next5(a)).slice(0, 7);
  const ts = adding || slot !== null || !f ? [] : Object.keys(T).filter(i => fold(T[i].name + " " + T[i].short).includes(f)).slice(0, 3);
  $("#s-out").innerHTML = [...ts.map(i => `<li><a href="#team-${T[i].short.toLowerCase()}">${shirt(i)}<span>${esc(T[i].name)}<small>Team</small></span></a></li>`), ...ps.map(p => `<li><a ${slot !== null ? `data-slot="${p.id}" ` : ""}href="${slot !== null ? "#picks" : adding ? `#compare-${[...picked.filter(x => x !== p.id), p.id].slice(-4).join("-")}` : `#player-${p.id}`}">${shirt(p.team)}<span>${esc(p.name)}<small>${T[p.team].name}, ${POS[p.pos]}</small></span><b>${fx(next1(p))}</b></a></li>`)].join("") || `<li class="soft">Nothing found.</li>`;
}
function search(mode) { adding = mode === "add"; slot = mode?.startsWith("slot") ? +mode[4] : null; $("#s-in").value = ""; $("#find").showModal(); hunt(); $("#s-in").focus(); }

// ---- Moving between screens ----
const go = h => { location.hash = h; };
const spots = {}; let here = "", clicked = false;
function route() {
  const h = location.hash.slice(1) || "home", [name, ...rest] = h.split("-"), known = {home, picks, players, teams, fixtures, player: () => player(+rest[0]), team: () => team(rest[0]), compare: () => compare(rest.map(Number)), model: () => {}, how: () => {}};
  const v = known[name] ? name : "home", top = clicked; clicked = false;
  const swap = () => {
    $$("main>[data-view]").forEach(s => s.hidden = s.dataset.view !== v);
    if (P.length) known[v](); else if (!["home", "picks", "model", "how"].includes(v)) $(`#v-${v}`).innerHTML = `<p class="empty">Loading stats…</p>`;
    const tab = {player: "players", compare: "players", team: "teams", how: "model"}[v] || v;
    $$("nav [data-tab]").forEach(a => a.dataset.tab === tab ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current"));
    const h1 = $(`[data-view=${v}] h1`); document.title = (v === "home" || !h1 ? "" : h1.textContent + " · ") + document.body.dataset.name;
    scrollTo(0, top ? 0 : spots[h] || 0); if (here && h1) h1.focus({preventScroll: true});
    here = h; if (P.length) tray();
  };
  if (here && document.startViewTransition && !matchMedia("(prefers-reduced-motion:reduce)").matches) document.startViewTransition(swap).ready.catch(() => {}); else swap();   // rejects when a second click interrupts it
}
addEventListener("hashchange", route);
addEventListener("scroll", () => { spots[here] = scrollY; }, {passive: true});
document.addEventListener("click", e => {
  const s = e.target.closest("[data-slot]"); if (s) { e.preventDefault(); duo[slot] = +s.dataset.slot; $("#find").close(); return advice(); }
  const a = e.target.closest("a[href^='#']"); if (a) { clicked = true; if ($("#find").open) $("#find").close(); if (a.hash === location.hash) scrollTo(0, 0); return; }
  if (e.target.id === "find") return $("#find").close();
  const b = e.target.closest("button"); if (!b) return; const d = b.dataset;
  if (d.open) return P.length && search(d.open);
  if (d.pick) return pick(+d.pick);
  if (d.drop) return go("compare-" + picked.filter(i => i !== +d.drop).join("-"));
  if (d.tip) { $("#read").textContent = d.tip; return; }
  const press = k => $$(`[data-${k}]`).forEach(x => x.setAttribute("aria-pressed", x === b));
  if (d.best) { by = d.best; press("best"); best(); note(); }
  else if (d.pos !== undefined) { q.pos = +d.pos; q.n = 40; press("pos"); rows(); }
  else if (d.view) { q.view = d.view; q.sort = VIEWS[d.view][0]; q.dir = -1; q.n = 40; press("view"); rows(); $("#p-table").scrollLeft = 0; }
  else if (d.sort) { if (q.sort === d.sort) q.dir *= -1; else { q.sort = d.sort; q.dir = COLS[d.sort].low ? 1 : -1; } rows(); $(`[data-sort=${d.sort}]`).focus({preventScroll: true}); }
  else if (b.id === "p-per") { q.per = !q.per; b.setAttribute("aria-pressed", q.per); if (q.per && q.mins < 270) $("#p-min").value = q.mins = 270; rows(); }
  else if (b.id === "more") { q.n += 60; rows(); }
  else if (d.metric) { metric = d.metric; press("metric"); $("#chart").innerHTML = bars(byId.get(+location.hash.split("-")[1])); }
  else if (d.twin !== undefined) { tq.win = +d.twin; press("twin"); teamRows(); map(); }
  else if (d.tsort) { if (tq.sort === d.tsort) tq.dir *= -1; else { tq.sort = d.tsort; tq.dir = d.tsort === "xgam" ? 1 : -1; } teamRows(); $(`[data-tsort=${d.tsort}]`).focus({preventScroll: true}); }
  else if (d.ftab) { fq.tab = d.ftab; press("ftab"); fbody(); }
  else if (d.side) { fq.side = d.side; fbody(); $(`[data-side=${d.side}]`).focus(); }
  else if (d.gw) { fq.gw = +d.gw; fbody(); $(`[data-gw="${d.gw}"]`).focus(); }
});
document.addEventListener("pointerover", e => { const b = e.target.closest?.("[data-tip]"); if (b) $("#read").textContent = b.dataset.tip; });
document.addEventListener("focusin", e => { if (e.target.dataset?.tip) $("#read").textContent = e.target.dataset.tip; });
document.addEventListener("input", e => {
  const id = e.target.id, v = e.target.value;
  if (id === "s-in") return hunt();
  const k = {"p-find": "find", "p-win": "win", "p-team": "team", "p-max": "max", "p-min": "mins"}[id]; if (!k) return;
  q[k] = k === "find" ? v : +v; q.n = 40; rows();
});
document.addEventListener("keydown", e => {
  const typing = /INPUT|SELECT|TEXTAREA/.test(e.target.tagName);
  if (P.length && ((e.key === "k" && (e.metaKey || e.ctrlKey)) || (e.key === "/" && !typing))) { e.preventDefault(); if (!$("#find").open) search(); }
  if ($("#find").open && ["ArrowDown", "ArrowUp", "Enter"].includes(e.key)) {
    const l = $$("#s-out a"), i = l.indexOf(document.activeElement);
    if (e.key === "Enter") { if (i < 0 && l[0]) { e.preventDefault(); l[0].click(); } return; }
    e.preventDefault(); (e.key === "ArrowDown" ? l[Math.min(i + 1, l.length - 1)] : i <= 0 ? $("#s-in") : l[i - 1])?.focus();
  }
});
let sized; const ro = new ResizeObserver(() => { clearTimeout(sized); sized = setTimeout(() => { if ($("#map") && here === "teams") map(); if ($("#line") && here.startsWith("compare")) line(picked.map(i => byId.get(i))); }, 120); }); ro.observe($("main"));

tick();
const load = f => fetch(f).then(r => { if (!r.ok) throw Error(f); return r.json(); });
route();
Promise.all([load("data.json"), load("matches.json")]).then(([d, m]) => {
  D = d; T = d.teams; LOG = m.players; m.columns.forEach((c, i) => C[c] = i);
  P = d.players.map(r => Object.fromEntries(d.columns.map((c, i) => [c, r[i]])));
  for (const p of P) { p.key = fold(`${p.name} ${p.full} ${T[p.team].name} ${T[p.team].short}`); byId.set(p.id, p); }
  home(); if (!/^#?(home|model|how)?$/.test(location.hash)) { here = ""; route(); }
}).catch(() => { $("#lists").innerHTML = `<p class="empty">The stats could not load. Check your connection and refresh the page.</p>`; $$("#k-live,#v-players,#v-teams,#v-fixtures,#v-player,#v-team,#v-compare").forEach(s => s.innerHTML = $("#lists").innerHTML); });
}
