
"use strict";
/* ---------- helpers (all text goes in with textContent, never as HTML) ---------- */
const $ = (s, r = document) => r.querySelector(s);
function setAttr(el, k, v) {
  if (v === false || v == null) return;
  if (k === "class") el.className = v;
  else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
  else el.setAttribute(k, v === true ? "" : v);
}
function h(tag, attrs, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) setAttr(el, k, v);
  for (const k of kids.flat()) if (k != null && k !== false) el.append(k.nodeType ? k : document.createTextNode(String(k)));
  return el;
}
const E = window.NPIEngine, D = window.NPI_DATA, SNAP = window.AZURE_DEMO_SNAPSHOT || null;
E.setTables(D);
const pct1 = (x) => (Math.round(x * 1000) / 10).toFixed(1) + "%";
const obj = (cols, row) => { const o = {}; cols.forEach((c, i) => { o[c] = row[i]; }); return o; };
const CASES = {standard: "ordinary", group_practice: "same practice, different doctor", family_same_address: "family at the same address",
  same_name_diff_person: "same name, different person", moved: "provider moved", name_change: "changed their name", "": "your own record"};

/* ---------- the rules, in the browser ---------- */
const REG = D.registry.rows.map(r => { const o = obj(D.registry.cols, r); o.address = o.practice_address; return o; });
const POOL = D.pool.rows.map(r => obj(D.pool.cols, r));
const TEST = D.test.rows.map(r => obj(D.test.cols, r));
const MATCH = E.buildMatcher(REG, POOL);
const BY_ID = Object.fromEntries(TEST.map(t => [t.record_id, t]));
/* The page's own rules engine runs on baked-in data when offline. When the server is
   running, it sends only the rows that share a clue with the record (S.ruleMatch), so
   the walk-through always uses the data the app was started with. */
const rulesOf = (raw) => (S.ruleMatch || MATCH).predict(Object.assign({}, raw, {npi: "", record_id: raw.record_id || "LIVE"}));
const heldBack = (res) => !E.decide(res.ensemble, E.THRESHOLD, E.MIN_MARGIN);

/* ---------- state ---------- */
const S = {live: false, status: null, records: [], ruleId: null, ruleRaw: null, ruleMatch: null, custom: false, reveal: false,
  aiId: null, review: null, asking: false, batch: null, outcomes: {}, meaning: null, meaningBusy: false, rules: null};

async function api(path, body) {
  const opt = body ? {method: "POST", headers: {"Content-Type": "application/json", "X-NPI-Demo": "1"}, body: JSON.stringify(body)} : {};
  const r = await fetch(path, opt);
  const data = await r.json();
  if (!r.ok) throw new Error(data.error || r.statusText);
  return data;
}
async function detect() {
  try {
    if (location.protocol === "file:") throw new Error("opened as a file");
    const st = await api("/api/status");
    if (typeof st.connected !== "boolean") throw new Error("not the demo server");
    S.live = true; S.status = st; S.records = await api("/api/records");
    S.rules = null; // worked out by the server, which can take a while on a big registry
  } catch {
    // No server (or not this one): fall back to the saved snapshot, if there is one.
    S.live = false;
    if (SNAP) { S.status = SNAP.status; S.records = SNAP.records; S.rules = SNAP.rules || []; }
  }
}
const connected = () => S.live && S.status && S.status.connected;
function previewReview(id) {
  const r = JSON.parse(JSON.stringify(SNAP.reviews[id]));
  if (r.request) r.request.system = SNAP.system;
  return r;
}
async function getReview(id) { return S.live ? api("/api/review?record=" + encodeURIComponent(id)) : previewReview(id); }
const statusOf = (id) => { const r = S.records.find(x => x.id === id); return r ? r.status : ""; };

/* ---------- banner ---------- */
function paintBanner() {
  const b = $("#banner"), st = S.status;
  b.className = "banner"; b.replaceChildren(h("span", {class: "dot"}));
  let title, text;
  if (S.live && st.connected) {
    b.classList.add("live"); title = "Live: connected to Azure OpenAI";
    text = `Chat deployment “${st.azure.chat_deployment}”, embeddings deployment “${st.azure.embedding_deployment}”, signed in with ${st.azure.auth}. Request budget: ${st.budget.used} of ${st.budget.max} used. Real answers appear when you press the AI buttons.`;
  } else if (S.live) {
    b.classList.add("off"); title = "Running on your computer, but not connected to Azure OpenAI";
    text = `${(st.problem || "No settings found").replace(/\.?$/, ".")} Step 1 works fully. In step 2 the requests are the real ones; the AI's answers are missing until the connection works.`;
  } else {
    title = "Preview mode: step 1 runs live in your browser, step 2 shows saved requests";
    text = "Every request in step 2 is the exact one the app would send. The AI's replies exist only in the live version, which runs on your computer (see “Run it”). Nothing here is made up in place of a reply.";
  }
  b.append(h("div", {}, h("b", {}, title), h("span", {class: "muted"}, text)));
}

/* ---------- hero numbers, approaches, funnel ---------- */
function counts() {
  const rs = S.records, acc = rs.filter(r => r.status === "accepted"), bl = rs.filter(r => r.status === "borderline"), held = rs.filter(r => r.status === "held");
  return {n: rs.length, acc, bl, held, right: acc.filter(r => r.base_correct).length};
}
function paintCounts() {
  for (const el of document.querySelectorAll(".n-records")) el.textContent = S.records.length;
}
function paintHero() {
  const c = counts();
  $("#h1n").textContent = c.n; $("#h2n").textContent = c.acc.length; $("#h3n").textContent = c.bl.length + c.held.length;
  $("#h2t").textContent = `${c.right} of ${c.acc.length} are the right provider`;
  $("#h3t").textContent = c.held.length ? `${c.bl.length} sent to the AI, ${c.held.length} with no plausible provider` : "the rules were not sure enough";
}
const APPROACHES = [
  ["registry", "Registry only", "Compare the record with the clean registry and take the best match."],
  ["pool", "Pool only", "Copy the ID from other source records that look like the same provider and already have one."],
  ["ensemble", "Registry + pool", "Run both. An ID that both propose gets a small bonus, and any near-tie blocks the answer."],
  ["ensemble-plus", "Registry + pool, smarter rules", "Adds vetoes (a different Jr/Sr or middle initial is a different person) and understands moves and name changes."]
];
function approachBars(r) {
  const bar = (label, v, cls) => h("div", {class: "barrow"}, h("span", {class: "lbl"}, label), h("div", {class: "track"}, h("i", {class: cls || "", style: `width:${Math.max(v > 0 ? 1.5 : 0, v * 100)}%`})), h("span", {class: "num"}, pct1(v)));
  return h("div", {class: "bars"}, bar("Answered", r.coverage), bar("Right", r.correct_rate), bar("Wrong", r.wrong_rate, "bad"));
}
function paintApproaches() {
  const box = $("#approaches"); box.replaceChildren();
  const rules = S.rules || [];
  const missing = S.rules ? "No numbers available." : "Working these out on your data…";
  for (const [key, title, text] of APPROACHES) {
    const r = rules.find(x => x.approach === key);
    box.append(h("div", {class: "approach"}, h("div", {}, h("h3", {}, title), h("p", {}, text)),
      r ? approachBars(r) : h("p", {class: "muted"}, missing)));
  }
  const total = rules.length ? rules[0].records : S.records.length;
  box.append(h("p", {class: "muted small flush"}, `Each bar is a share of all ${total} records. A record the rules are not sure about is left blank, which is why “answered” can be below 100% while “wrong” stays near zero.`));
}
async function loadApproaches() {
  if (S.rules) return;
  try { S.rules = await api("/api/approaches"); }
  catch { S.rules = []; }
  paintApproaches();
}
function paintFunnel() {
  const c = counts(), f = $("#funnel"); f.replaceChildren();
  const row = (label, v, cls) => f.append(h("div", {class: "frow"}, h("span", {}, label), h("div", {class: "fbar"}, h("i", {class: cls || "", style: `width:${Math.max(1.5, 100 * v / c.n)}%`})), h("span", {class: "fnum"}, v)));
  row("All records with a missing ID", c.n);
  row("Answered by the rules", c.acc.length, "good");
  row("Held back for the AI", c.bl.length, "ai");
  if (c.held.length) row("No plausible provider", c.held.length, "warn");
  $("#funnelNote").textContent = `Of the ${c.acc.length} answers the rules gave, ${c.right} were the right provider${c.right === c.acc.length ? " (none wrong)" : ""}. “Held back” means the rules found candidates but did not have enough proof to name one, so nothing is guessed.`;
}

/* ---------- step 1: one record through the rules ---------- */
const FIELDS = [["last", "Last name"], ["first", "First name"], ["street", "Street"], ["phone", "Phone"], ["suffix", "Jr / Sr"], ["specialty", "Specialty"], ["zip", "ZIP"]];
const CLUE = {last3: "same state, same start of surname", initials: "same state and initials (either order)", phone: "same phone number", address: "same house number and ZIP"};
const RULE_TEXT = {plain: "Plain weighted comparison.", veto: "Vetoed: a different Jr/Sr or middle initial means a different person.",
  "specialty-differs": "Specialty differs, so no change of address or name is allowed to explain the gap.",
  moved: "Looks like the same provider who moved: the name agrees and only the place differs, so the score uses the name evidence (capped at 0.90).",
  renamed: "Looks like the same provider who changed surname: first name and place agree, so the score uses everything but the surname (capped at 0.90).",
  "plain-higher": "A move or rename was suspected, but the plain score was already higher."};
const kv = (pairs) => h("div", {class: "kv"}, pairs.map(([k, v]) => h("div", {}, h("small", {}, k), h("b", {}, v))));
function step(no, title, say, body, ai) {
  return h("div", {class: "step" + (ai ? " ai" : "")}, h("div", {class: "sn"}, no), h("div", {}, h("h3", {}, title), h("p", {class: "say"}, say), body));
}
const fullName = (r) => [r.first_name, r.middle_name, r.last_name, r.suffix].filter(Boolean).join(" ");

const liveMatcher = (d) => E.buildMatcher(
  d.registry.rows.map(r => obj(d.registry.cols, r)), d.pool.rows.map(r => obj(d.pool.cols, r)),
  {registry: d.registry.totalRows, pool: d.pool.totalRows});
const ruleNote = (msg) => $("#ruleSteps").replaceChildren(h("div", {class: "notice"}, msg));
async function loadRule(id) {
  S.ruleId = id; S.custom = false; S.reveal = false;
  if (S.live) {
    try {
      const d = await api("/api/rules?record=" + encodeURIComponent(id));
      if (S.ruleId !== id) return; // another record was picked while this one loaded
      S.ruleMatch = liveMatcher(d); S.ruleRaw = d.record;
    } catch (e) { ruleNote("Could not load this record from the app: " + e.message); return; }
  } else if (BY_ID[id]) {
    S.ruleMatch = null; S.ruleRaw = Object.assign({}, BY_ID[id]);
  } else {
    ruleNote("The offline page holds the step-by-step rules only for the records it was built with. Start the live app (npifinder-demo) to walk through " + id + ".");
    return;
  }
  paintRule();
}
const asList = (x) => (Array.isArray(x) ? x : [x]);
function stepRecord(raw) {
  const place = [raw.address, raw.city, raw.state, raw.zip].filter(Boolean).join(", ");
  const shown = [fullName(raw) || "(no name)", raw.specialty || "(no specialty)", place || "(no address)", raw.phone ? "phone " + raw.phone : "(no phone)"];
  return step(1, "The record as it arrived", "This is all the app has to go on. The ID is missing, and the other fields can be misspelled, abbreviated or out of date.",
    h("div", {class: "box"}, h("div", {class: "mono"}, shown.join(" · ")),
      !S.custom && h("div", {class: "muted small gap-top"}, `${raw.record_id} · kind of case: ${CASES[raw.case_type] || raw.case_type}`)));
}
function stepTidy(raw, P) {
  const nickname = P.first !== P.first_raw ? " (nickname expanded)" : "";
  const tidy = [["First name", raw.first_name, P.first + nickname], ["Last name", raw.last_name, P.last], ["Street", raw.address, P.street],
    ["Phone", raw.phone, P.phone || "(not a valid phone)"], ["Jr / Sr", raw.suffix, P.suffix || "(none)"], ["ZIP", raw.zip, P.zip || "(none)"]];
  return step(2, "Tidy up", "Both sides are put in the same form before comparing: case and accents removed, nicknames and street words (Street, St, Avenue, Ave) made uniform, phones reduced to digits.",
    h("div", {class: "tablewrap"}, h("table", {}, h("thead", {}, h("tr", {}, ["Field", "As typed", "Tidied"].map(x => h("th", {}, x)))),
      h("tbody", {}, tidy.map(([a, b, c]) => h("tr", {}, h("td", {}, a), h("td", {class: "mono"}, b || "(empty)"), h("td", {class: "mono"}, c)))))));
}
function candidateLine(c, i, truth) {
  const r = c.row.raw, isTruth = truth && c.npi === truth && S.reveal;
  const who = `${[r.first_name, r.last_name, r.suffix].filter(Boolean).join(" ")}, ${r.specialty || "no specialty"}, ${r.city || ""} ${r.state || ""}`;
  return h("div", {class: "cand" + (isTruth ? " truth" : "")}, h("div", {class: "n"}, i + 1),
    h("div", {}, who, h("span", {class: "npi"}, "NPI " + c.npi), h("span", {class: "why"}, "found by: " + c.clues.map(k => CLUE[k]).join("; "))),
    h("div", {class: "s"}, c.score.toFixed(2)));
}
function shortlistBox(r, label, truth) {
  const top = r.ranked.slice(0, 3);
  const note = `${r.totalRows.toLocaleString()} rows looked at only through clues; ${r.sharedClue} shared a clue, ${r.sameStateCount} in the same state, ${r.npiCount} different providers scored.`;
  const list = top.length ? h("div", {class: "cands gap-top"}, top.map((c, i) => candidateLine(c, i, truth))) : h("p", {class: "muted small gap-top"}, "No candidates.");
  return h("div", {class: "box"}, h("b", {}, label), h("div", {class: "muted small"}, note), list);
}
function stepShortlist(res, truth) {
  return step(3, "Build a shortlist", "Comparing against every provider would be slow, so the app first collects rows that share a clue with the record (same phone, same house number and ZIP, same start of surname). Only those are scored. The registry and the pool each produce their own shortlist.",
    h("div", {class: "two"}, shortlistBox(res.registry, "Registry", truth), shortlistBox(res.pool, "Pool of other records", truth)));
}
function simCell(sim) {
  if (sim === null) return h("span", {class: "muted"}, "not compared");
  return h("span", {}, h("span", {class: "simbar"}, h("i", {style: `width:${sim * 100}%`})), sim.toFixed(2));
}
function compareTable(P, pick) {
  const d = pick.detail, c = pick.row;
  const rows = FIELDS.map(([f, label]) => {
    const a = f === "first" ? P.first : P[f], b = f === "first" ? c.first : c[f];
    return h("tr", {}, h("td", {}, label), h("td", {class: "mono"}, a || "(empty)"), h("td", {class: "mono"}, b || "(empty)"),
      h("td", {}, simCell(d.sims[f])), h("td", {class: "r"}, E.WEIGHTS[f].toFixed(1)));
  });
  const heads = ["Field", "This record", "Best candidate", "Alike (0 to 1)", "Weight"].map((x, i) => h("th", {class: i === 4 ? "r" : ""}, x));
  const swapNote = d.swapped ? "The first and last name looked swapped, so they were compared the other way round (the table shows them as typed). " : "";
  return h("div", {}, h("div", {class: "tablewrap"}, h("table", {class: "sims"}, h("thead", {}, h("tr", {}, heads)), h("tbody", {}, rows))),
    kv([["Weighted average", d.plain.toFixed(2)], ["Rule applied", d.rule === "plain" ? "none needed" : d.rule], ["Final score", d.final.toFixed(2)]]),
    h("p", {class: "muted small gap-top"}, swapNote + (RULE_TEXT[d.rule] || "")));
}
function stepCompare(res) {
  const topNpi = res.ensemble.npi;
  const pick = [...res.registry.ranked, ...res.pool.ranked].filter(c => c.npi === topNpi).sort((a, b) => b.score - a.score)[0];
  const body = pick ? compareTable(res.record, pick) : h("p", {class: "muted"}, "Nothing to compare: no candidate shared a clue with this record.");
  return step(4, "Compare field by field", "The best candidate is compared on name, street, phone, Jr/Sr, specialty and ZIP. Fields missing on either side are left out rather than counted as a mismatch, and important fields weigh more.", body);
}
function decideMessage(ens, held) {
  const bar = E.THRESHOLD.toFixed(2);
  if (!ens.npi) return ["warn", "No candidate at all, so the record stays blank."];
  if (!held) return ["good", `Accepted: NPI ${ens.npi}. The score clears ${bar} and the lead over the next provider clears ${E.MIN_MARGIN.toFixed(2)}.`];
  if (ens.score < E.THRESHOLD) return ["warn", `Held back: the best candidate scores ${ens.score.toFixed(2)}, below the bar of ${bar}.`];
  return ["warn", `Held back: the score is high enough but the lead over the next different provider is only ${ens.margin.toFixed(2)} (needs ${E.MIN_MARGIN.toFixed(2)}). Two providers look alike, so naming either one would be a coin flip.`];
}
function outcomeTag(ens, held, truth) {
  if (held) return h("span", {class: "tag plain"}, "not answered");
  return ens.npi === truth ? h("span", {class: "tag good"}, "correct") : h("span", {class: "tag bad"}, "wrong");
}
function answerKeyBox(ens, held, truth) {
  const key = h("div", {class: "gap-top-lg"});
  if (S.reveal) key.append(h("div", {class: "box"}, "True NPI: ", h("b", {class: "mono"}, truth), "  ", outcomeTag(ens, held, truth)));
  else key.append(h("button", {type: "button", class: "btn ghost", onclick: () => { S.reveal = true; paintRule(); }}, "Reveal the answer key"));
  return key;
}
function stepDecide(ens, held, truth) {
  const bar = h("div", {}, h("div", {class: "bar"}, h("i", {style: `width:${Math.min(100, ens.score * 100)}%`}), h("u", {style: `left:${E.THRESHOLD * 100}%`, title: "confidence bar"})),
    h("div", {class: "legend"}, h("span", {}, "Score " + ens.score.toFixed(2)), h("span", {}, "Bar at " + E.THRESHOLD.toFixed(2) + " (black line)")));
  const [cls, msg] = decideMessage(ens, held);
  const agree = (ens.totals?.[0]?.agree ?? 0) > 1;
  const decision = h("div", {}, bar, kv([["Score", ens.score.toFixed(2)], ["Lead over next provider", ens.margin.toFixed(2)], ["Registry and pool agree", agree ? "yes (+0.05 bonus)" : "no, or only one found it"]]),
    h("div", {class: "result gap-top-md " + cls}, msg));
  if (truth) decision.append(answerKeyBox(ens, held, truth));
  return step(5, "Decide", "The registry's and pool's best answers are combined. The app answers only when the score is high enough and the best provider is clearly ahead of the next different one.", decision);
}
function handoffAction(raw) {
  if (S.custom) return ownAiButton();
  if (statusOf(raw.record_id) === "borderline") return h("button", {type: "button", class: "btn ai", onclick: () => gotoAi(raw.record_id)}, "See what the AI does with it ↓");
  return h("span", {class: "muted small"}, "The app would not send this one (no candidate scored high enough to be worth asking about).");
}
function stepHandoff(raw, ens, held) {
  if (!held) return [];
  if (!ens.npi) return [step(6, "Left for a person", "Nothing plausible was found, so the app does not ask the AI. The record stays blank and goes to a person.", h("div", {class: "result warn"}, "Blank, for review."), false)];
  const body = h("div", {}, h("div", {class: "result warn"}, "Held back by the rules."), h("div", {class: "row gap-top-md"}, handoffAction(raw)));
  const out = [step(6, "Hand-off to the AI", "This record is not answered by the rules, but it has plausible candidates. That is exactly the kind of record the AI is asked about.", body, true)];
  if (S.custom) out.push(h("div", {id: "ownAi"}));
  return out;
}
function paintRule() {
  const root = $("#ruleSteps"); root.replaceChildren();
  const raw = S.ruleRaw, res = rulesOf(raw), held = heldBack(res);
  const truth = S.custom ? "" : raw.true_npi;
  root.append(stepRecord(raw), stepTidy(raw, res.record), stepShortlist(res, truth), stepCompare(res), stepDecide(res.ensemble, held, truth),
    ...asList(stepHandoff(raw, res.ensemble, held)));
}
function ownAiButton() {
  if (!connected()) return h("span", {class: "muted small"}, S.live ? "Not connected to Azure OpenAI yet." : "Asking the AI about your own record needs the live version.");
  return h("button", {class: "btn ai", onclick: async () => {
    const out = $("#ownAi"); out.replaceChildren(h("div", {class: "notice"}, "Asking…"));
    try {
      const rv = await api("/api/review", {fields: S.ruleRaw, ask: true}); await refreshStatus();
      out.replaceChildren(h("div", {class: "card", style: "margin-top:16px"}, h("h3", {}, "The AI on your record"), h("div", {class: "mt2"}, verdictBlock(rv)), h("div", {class: "mt2"}, decisionBlock(rv, false))));
    } catch (e) { out.replaceChildren(h("div", {class: "notice"}, "The request failed: " + e.message)); }
  }}, "Ask the AI about my record");
}
function gotoAi(id) { $("#apick").value = id; chooseAi(id).then(() => $("#ai").scrollIntoView({behavior: "smooth"})); }

/* ---------- pickers ---------- */
function paintRulePicker() {
  const sel = $("#pick"); sel.replaceChildren();
  const group = (label, list) => {
    if (!list.length) return;
    const g = h("optgroup", {label});
    for (const r of list) g.append(h("option", {value: r.id}, `${r.id} · ${r.text} · ${CASES[r.case_type] || r.case_type}`));
    sel.append(g);
  };
  group("Held back by the rules (these go to the AI)", S.records.filter(r => r.status === "borderline"));
  group("Rules found no plausible provider", S.records.filter(r => r.status === "held"));
  group("Answered by the rules", S.records.filter(r => r.status === "accepted"));
  sel.value = S.ruleId;
}
function paintAiPicker() {
  const sel = $("#apick"); sel.replaceChildren();
  for (const r of S.records.filter(x => x.status === "borderline")) sel.append(h("option", {value: r.id}, `${r.id} · ${r.text} · ${CASES[r.case_type] || r.case_type}`));
  sel.value = S.aiId;
}

/* ---------- step 2: the AI on a held-back record ---------- */
async function chooseAi(id) {
  S.aiId = id; S.asking = false; S.meaning = null; S.revealAi = false;
  $("#apick").value = id;
  S.review = await getReview(id);
  paintAi(); paintMeaning();
}
function paintAi() {
  const r = S.review, root = $("#aiSteps"); root.replaceChildren();
  if (!r) return;
  const b = r.base, st = S.status;
  root.append(step(1, "Why the rules did not answer",
    "The rules found candidates but not enough proof. The AI is asked only about records like this, never the ones the rules already settled.",
    h("div", {}, h("div", {class: "box"}, h("div", {class: "muted small"}, "The record with the missing ID"), h("div", {class: "mono", style: "margin-top:4px"}, r.record.text), h("div", {style: "margin-top:10px"}, h("span", {class: "tag ai"}, "held back, goes to the AI"))),
      kv([["Match strength", b.score.toFixed(2)], ["Lead over next candidate", b.margin.toFixed(2)], ["Bar to clear", st.threshold.toFixed(2)], ["Lead needed", st.min_margin.toFixed(2)]]),
      h("p", {style: "margin-top:10px"}, r.why)), true));
  const cl = r.candidates.length ? h("div", {class: "cands"}, r.candidates.map(c => h("div", {class: "cand" + (S.revealAi && r.answer && c.npi === r.answer.true_npi ? " truth" : "")},
    h("div", {class: "n"}, c.number), h("div", {}, c.text, h("span", {class: "npi"}, "NPI " + c.npi)), h("div", {class: "s"}, c.score.toFixed(2))))) : h("p", {class: "muted"}, "There are no candidates, so there is nothing to send.");
  root.append(step(2, "The shortlist", `The ${st.settings.candidates} best different providers from the registry and the pool. The AI can choose only among these, so it can never name a provider the rules did not already find. Numbers on the right are the rules' match strength.`, cl, true));
  if (r.request) {
    root.append(step(3, "What the AI is shown", "Two pieces of text are sent: the standing instructions, and one short message with the record and the numbered shortlist. Nothing else: no other records, no history. This is the exact text.",
      h("div", {}, h("div", {class: "box"}, h("div", {class: "muted small"}, "Message about this record"), h("pre", {class: "msg", style: "margin-top:6px"}, r.request.user)),
        h("details", {}, h("summary", {}, "The standing instructions, in short and in full"),
          h("ul", {class: "tight"},
            h("li", {}, "Say “none” unless the evidence clearly points to one candidate. Two equally good candidates means none."),
            h("li", {}, "The right provider may not be on the list, so the closest one is not automatically right."),
            h("li", {}, "A different Jr/Sr, middle name or specialty means a different person, even at the same address."),
            h("li", {}, "A shared address or phone alone is not enough, since relatives and colleagues share them."),
            h("li", {}, "Rate your own confidence honestly: high, medium or low.")),
          h("pre", {class: "msg"}, r.request.system))), true));
  }
  const sc = st.settings.scores;
  root.append(step(4, "What the AI may answer", "The answer must fit a fixed form, enforced by Azure itself, which keeps it from rambling or making things up.",
    h("div", {class: "box"}, h("ul", {class: "tight"},
      h("li", {}, h("b", {}, "choice"), ": ", r.candidates.length ? `one of ${r.candidates.map(c => c.number).join(", ")}, or none` : "none"),
      h("li", {}, h("b", {}, "confidence"), ": high, medium or low"),
      h("li", {}, h("b", {}, "reason"), ": one sentence, kept for review, never used to decide")),
      h("div", {class: "map"}, ["high", "medium", "low"].map(k => h("div", {}, h("small", {class: "muted"}, k + " confidence becomes"), h("div", {}, h("b", {}, sc[k].toFixed(2)), h("span", {class: "muted small"}, sc[k] >= st.threshold ? "  passes the bar" : "  below the bar")))))), true));
  root.append(step(5, "The AI's answer", "This is the one step that spends a request and sends the record to Azure OpenAI.", h("div", {}, askBlock(r)), true));
  root.append(step(6, "From answer to decision", "The AI's confidence becomes a score, with a full lead of 1.00 if it picked someone. The same confidence bar the rules faced decides.", decisionBlock(r, true), true));
}
function verdictBlock(r) {
  const v = r.verdict;
  if (!v) return h("div", {class: "notice"}, r.skipped || "No answer.");
  if (v.error) return h("div", {class: "notice"}, "The AI's reply could not be used (" + v.error + "), so the app leaves this record unanswered.");
  const pick = v.choice === "none" ? "none of them" : "candidate " + v.choice;
  return h("div", {class: "verdict"}, h("div", {}, h("b", {}, "The AI picked " + pick), h("span", {class: "tag ai", style: "margin-left:8px"}, v.confidence + " confidence")), h("q", {}, "“" + v.reason + "”"), h("div", {class: "muted small", style: "margin-top:6px"}, "A real reply from your Azure deployment."));
}
function askBlock(r) {
  const out = h("div", {});
  if (r.verdict) { out.append(verdictBlock(r)); return out; }
  const can = connected() && !S.asking;
  out.append(h("button", {class: "btn ai", disabled: !can || null, onclick: doAsk}, S.asking ? "Asking…" : "Ask the AI about this record"));
  if (r.skipped) out.append(h("div", {class: "notice"}, r.skipped));
  if (!connected()) out.append(h("div", {class: "notice"}, S.live ? "Not connected to Azure OpenAI yet: " + (S.status.problem || "no settings found") + "." : "Preview mode: no live AI here. The request above is exactly what would be sent. Run the demo on your computer to see the reply."));
  else out.append(h("p", {class: "muted small", style: "margin-top:8px"}, `Uses 1 request of your budget (${S.status.budget.used} of ${S.status.budget.max} used) and sends this synthetic record to your Azure resource.`));
  return out;
}
function outcomeOf(rv) {
  const f = rv.final;
  if (!f) return null;
  return f.accepted ? {accepted: true, right: !!rv.answer && f.npi === rv.answer.true_npi} : {accepted: false, right: false};
}
async function doAsk() {
  S.asking = true; paintAi();
  try {
    S.review = await api("/api/review", {record: S.aiId, ask: true});
    S.outcomes[S.aiId] = outcomeOf(S.review);
  } catch (e) { S.review.skipped = "The request failed: " + e.message; }
  S.asking = false; await refreshStatus(); paintAi(); paintScore();
}
async function refreshStatus() {
  if (!S.live) return;
  S.status = await api("/api/status"); paintBanner();
  if (!S.batch || !S.batch.running) paintBatch();
}
function aiDecisionMessage(f, asked, st) {
  if (f.accepted) return ["good", `The AI's pick is accepted: NPI ${f.npi}.`];
  if (asked && f.npi) return ["warn", `The AI leaned towards NPI ${f.npi} but not confidently enough (score ${f.score.toFixed(2)} is below ${st.threshold.toFixed(2)}), so the record is left for a person to review.`];
  if (asked) return ["warn", "The AI said none, so the record is left blank for a person to review. Leaving it blank is the safe outcome."];
  return ["warn", "Not decided yet. Until the AI answers, the record stays blank."];
}
function aiOutcomeTag(f, truth) {
  if (!f.accepted) return null;
  return f.npi === truth ? h("span", {class: "tag good"}, "correct") : h("span", {class: "tag bad"}, "wrong");
}
function aiKeyBlock(r, f) {
  const k = h("div", {class: "gap-top-lg"});
  if (!S.revealAi) {
    k.append(h("button", {type: "button", class: "btn ghost", onclick: () => { S.revealAi = true; paintAi(); paintMeaning(); }}, "Reveal the answer key"));
    return k;
  }
  const a = r.answer, truth = a.true_npi, onList = r.candidates.some(c => c.npi === truth);
  k.append(h("div", {class: "box"}, h("div", {}, "True NPI: ", h("b", {class: "mono"}, truth), "  ", aiOutcomeTag(f, truth)),
    h("div", {class: "muted small gap-top-sm"}, `Kind of case: ${CASES[a.case_type] || a.case_type}. The true provider ${onList ? "is" : "is not"} on the shortlist.`)));
  return k;
}
function decisionBlock(r, key) {
  const st = S.status, f = r.final, asked = !!r.verdict;
  const score = asked ? f.score : r.base.score;
  const wrap = h("div", {}, h("div", {class: "bar"}, h("i", {style: `width:${Math.min(100, score * 100)}%`}), h("u", {style: `left:${st.threshold * 100}%`, title: "confidence bar"})),
    h("div", {class: "legend"}, h("span", {}, (asked ? "AI score " : "Rules' match strength ") + score.toFixed(2)), h("span", {}, "Bar at " + st.threshold.toFixed(2) + " (black line)")));
  const [cls, msg] = aiDecisionMessage(f, asked, st);
  wrap.append(h("div", {class: "result gap-top-md " + cls}, msg));
  if (key && r.answer) wrap.append(aiKeyBlock(r, f));
  return wrap;
}

/* ---------- all held-back records ---------- */
function paintBatch() {
  const body = $("#batchBody"); body.replaceChildren();
  const bl = S.records.filter(r => r.status === "borderline"), b = S.batch;
  body.append(h("p", {}, `The rules held back ${bl.length} records. Without the AI, every one of them stays blank and goes to a person.`));
  if (!b) {
    if (connected()) {
      const need = bl.length, left = S.status.budget.max - S.status.budget.used;
      body.append(h("button", {class: "btn ai", disabled: need > left || null, onclick: runBatch}, `Ask the AI about all ${need} held-back records`),
        h("p", {class: "muted small", style: "margin-top:8px"}, `Uses ${need} requests (${left} left in your budget) and sends these ${need} synthetic records to your Azure resource.`));
    } else body.append(h("div", {class: "notice"}, "The summary of what the AI actually did appears here in the live version. In preview mode there are no AI answers to summarise, so none are shown."));
  } else if (b.running) {
    body.append(h("p", {}, `Asking… ${b.rows.length} of ${bl.length} done.`));
  } else {
    const good = b.rows.filter(x => x.ok === "right").length, wrong = b.rows.filter(x => x.ok === "wrong").length, blank = b.rows.length - good - wrong;
    body.append(h("div", {class: "grid g3"}, [["Accepted and right", good], ["Accepted and wrong", wrong], ["Left for a person", blank]].map(([k, v]) => h("div", {class: "card center"}, h("b", {style: "font-size:2rem;display:block"}, v), h("span", {class: "muted small"}, k)))));
    body.append(h("p", {class: "muted small", style: "margin:10px 0"}, `Compare: with the rules alone all ${bl.length} were left for a person. Wrong answers are the number that matters most; the project target is under 0.5% of all records.`));
    body.append(h("div", {class: "tablewrap"}, h("table", {}, h("thead", {}, h("tr", {}, ["Record", "Kind of case", "AI said", "Confidence", "Result"].map(x => h("th", {}, x)))),
      h("tbody", {}, b.rows.map(x => h("tr", {}, h("td", {}, x.id), h("td", {}, x.kind), h("td", {}, x.pick), h("td", {}, x.conf), h("td", {}, h("span", {class: "tag " + BATCH_TAG[x.ok]}, x.label))))))));
  }
}
const BATCH_TAG = {right: "good", wrong: "bad", blank: "warn"};
function pickText(v) {
  if (!v) return "–";
  if (v.error) return "(unusable reply)";
  return v.choice === "none" ? "none" : "candidate " + v.choice;
}
async function runBatch() {
  const bl = S.records.filter(r => r.status === "borderline");
  S.batch = {running: true, rows: []}; paintBatch();
  for (const rec of bl) {
    let rv;
    try { rv = await api("/api/review", {record: rec.id, ask: true}); } catch { break; }
    const v = rv.verdict, o = outcomeOf(rv);
    S.outcomes[rec.id] = o;
    let ok = "blank", label = "left for a person";
    if (o && o.accepted) { ok = o.right ? "right" : "wrong"; label = ok; }
    S.batch.rows.push({id: rec.id, kind: CASES[rec.case_type] || rec.case_type, pick: pickText(v), conf: (v && v.confidence) || "–", ok, label});
    paintBatch(); paintScore();
  }
  S.batch.running = false; await refreshStatus(); paintBatch(); paintScore();
}

/* ---------- search by meaning ---------- */
function meaningLabel(done) {
  if (S.meaningBusy) return "Searching…";
  return done ? "Searched ✓ (pick another record to search again)" : "Search by meaning for this record";
}
function firstSearchNote() {
  const n = S.status.settings.embed_requests;
  const cost = n ? `at most ${n.toLocaleString()} requests, one per batch of rows` : "one request per batch of rows";
  return `The first time, the registry and the other known records are turned into numbers: ${cost}. After that each search costs 1.`;
}
function paintMeaning() {
  const body = $("#meaningBody"); body.replaceChildren();
  const m = S.meaning, r = S.review;
  if (!r) return;
  body.append(h("div", {class: "box mt2"}, h("div", {class: "muted small"}, "The text turned into numbers for this record, and for every provider in the registry once:"), h("div", {class: "mono", style: "margin-top:6px"}, m ? m.query_text : r.record.text)));
  if (m && m.candidates && m.candidates.length) {
    body.append(h("p", {style: "margin-top:12px"}, `The ${m.candidates.length} closest providers, out of ${m.reference_rows} compared (1.00 would be identical):`),
      h("div", {class: "cands"}, m.candidates.map((c, i) => h("div", {class: "cand" + (S.revealAi && m.answer && c.npi === m.answer.true_npi ? " truth" : "")}, h("div", {class: "n"}, i + 1), h("div", {}, c.text, h("span", {class: "npi"}, "NPI " + c.npi)), h("div", {class: "s"}, c.similarity.toFixed(3))))),
      h("p", {class: "muted small", style: "margin-top:8px"}, "Closeness here is a different kind of number from the rules' match strength, so the two cannot be mixed directly."));
  } else if (m && m.skipped) body.append(h("div", {class: "notice"}, m.skipped));
  const done = !!(m && m.candidates && m.candidates.length);
  body.append(h("div", {class: "gap-top-lg"}, h("button", {type: "button", class: "btn ai", disabled: !connected() || S.meaningBusy || done || null, onclick: doMeaning}, meaningLabel(done)),
    !m && connected() && h("p", {class: "muted small gap-top-md"}, firstSearchNote())));
  if (!connected()) body.append(h("div", {class: "notice"}, S.live ? "Not connected to Azure OpenAI yet." : "Preview mode: the numbers come from the embeddings model, which only exists in the live version."));
}
async function doMeaning() {
  S.meaningBusy = true; paintMeaning();
  try { S.meaning = await api("/api/meaning", {record: S.aiId}); }
  catch (e) { S.meaning = {candidates: [], skipped: "The request failed: " + e.message, query_text: S.review.record.text}; }
  S.meaningBusy = false; await refreshStatus(); paintMeaning(); paintBatch();
}

/* ---------- the combined result ---------- */
function scoreCard(title, big, line, extra, cls) {
  return h("div", {class: "card " + (cls || "")}, h("h3", {}, title), h("b", {class: "big gap-top-sm"}, big), h("div", {class: "muted small"}, line), extra);
}
function aiColumnNote(have, aiWrong, still) {
  if (have) return `${aiWrong} wrong · ${still} still blank`;
  return S.live ? "Press an AI button above to fill this in." : "Live version only: preview mode has no AI replies.";
}
function paintScore() {
  const c = counts(), n = c.n, box = $("#score"); box.replaceChildren();
  const asked = Object.values(S.outcomes).filter(Boolean);
  const aiRight = asked.filter(o => o.accepted && o.right).length, aiWrong = asked.filter(o => o.accepted && !o.right).length;
  const have = asked.length > 0;
  const right = c.right + aiRight, wrong = c.acc.length - c.right + aiWrong, blank = n - right - wrong;
  box.append(
    scoreCard("Rules only", pct1(c.right / n), `right (${c.right} of ${n})`, h("div", {class: "mt2 small"}, `${c.acc.length - c.right} wrong · ${c.bl.length + c.held.length} left blank for a person`)),
    scoreCard("AI on the leftovers", have ? `${aiRight} right` : "–", have ? `${asked.length} of ${c.bl.length} held-back records asked` : "no AI answers yet",
      h("div", {class: "mt2 small"}, aiColumnNote(have, aiWrong, asked.length - aiRight - aiWrong)), "ai-col"),
    scoreCard("Rules plus AI", pct1(right / n), have ? `right (${right} of ${n})` : "same as rules only until the AI answers",
      h("div", {class: "mt2 small"}, `${wrong} wrong (${pct1(wrong / n)}) · ${blank} left blank for a person`)));
  $("#resultLead").textContent = have
    ? "The rules do the bulk of the work and make almost no mistakes. The AI is then asked only about what they held back, and its answers are held to the same confidence bar."
    : "The rules answer most records on their own. What the AI adds is a chance to settle the records the rules held back; run the live version to see how much it adds and what it costs in wrong answers.";
  $("#scoreNote").textContent = "Target: under 0.5% wrong. Records the AI also leaves blank still go to a person; leaving a record blank is the safe outcome.";
}

/* ---------- your own record ---------- */
const OWN = [["first_name", "First name"], ["last_name", "Last name"], ["suffix", "Jr / Sr"], ["specialty", "Specialty"], ["address", "Street"], ["city", "City"], ["state", "State"], ["zip", "ZIP"], ["phone", "Phone"]];
function setupOwn() {
  const f = $("#ownForm");
  for (const [k, label] of OWN) f.append(h("label", {}, label, h("input", {name: k, autocomplete: "off"})));
  $("#ownBtn").onclick = () => $("#ownWrap").classList.toggle("hidden");
  $("#ownGo").onclick = async () => {
    const raw = Object.assign({middle_name: "", record_id: "MINE"}, Object.fromEntries([...f.querySelectorAll("input")].map(i => [i.name, i.value.trim()])));
    S.ruleId = null; S.custom = true; S.reveal = false;
    if (S.live) {
      try { S.ruleMatch = liveMatcher(await api("/api/rules", {fields: raw})); }
      catch (e) { ruleNote("Could not run your record: " + e.message); return; }
    } else S.ruleMatch = null;
    S.ruleRaw = raw; paintRule(); $("#ruleSteps").scrollIntoView({behavior: "smooth"});
  };
}

/* ---------- NPI check ---------- */
function npiProblem(v) {
  return v.length === 10 && /^\d+$/.test(v) ? "Fails the check digit" : "Not ten digits starting with 1 or 2";
}
function npiCheck() {
  const v = $("#npiIn").value.trim(), out = $("#npiOut"), ok = E.isValidNpi(v);
  out.textContent = ok ? "Passes the check" : npiProblem(v);
  out.className = "tag " + (ok ? "good" : "bad");
}

/* ---------- start ---------- */
/* Step the selection of a <select> by ``d`` (wrapping round) and load that record. */
function move(sel, d, go) {
  const options = [...sel.options], i = options.findIndex(x => x.value === sel.value);
  go(options[(i + d + options.length) % options.length].value);
}
function wirePicker(prefix, sel, go) {
  $(sel).onchange = (e) => go(e.target.value);
  $("#" + prefix + "prev").onclick = () => move($(sel), -1, go);
  $("#" + prefix + "next").onclick = () => move($(sel), 1, go);
}
function firstRecordId() {
  const preferred = S.records.find(r => r.id === "R000091") || S.records.find(r => r.status === "borderline") || S.records[0];
  return preferred.id;
}
async function start() {
  await detect();
  if (!S.records.length) { $("#banner").lastChild.textContent = "No data found: run `npifinder-demo`, or keep snapshot.js next to this page."; return; }
  paintCounts(); paintBanner(); paintHero(); paintApproaches(); paintFunnel(); paintBatch(); paintScore(); setupOwn();
  loadApproaches();
  $("#npiIn").addEventListener("input", npiCheck); npiCheck();
  const firstRule = firstRecordId();
  S.ruleId = firstRule; paintRulePicker();
  wirePicker("", "#pick", loadRule);
  loadRule(firstRule);
  const held = S.records.filter(r => r.status === "borderline");
  if (!held.length) { $("#aiLead").textContent = "The rules answered or ruled out every record, so there is nothing left for the AI."; return; }
  S.aiId = held[0].id; paintAiPicker();
  wirePicker("a", "#apick", chooseAi);
  await chooseAi(S.aiId);
}
start();
