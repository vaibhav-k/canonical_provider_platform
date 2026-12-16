/* NPI matching engine: a line-by-line port of the Python package `npifinder`
   (normalize, scoring, matchers, evaluate). Used by the explainer page. */
(function (root) {
  'use strict';

  const WEIGHTS = { last: 3.0, first: 2.0, street: 2.0, phone: 2.0, suffix: 1.5, specialty: 1.0, zip: 0.5 };
  const FIELD_ORDER = ['last', 'first', 'street', 'phone', 'suffix', 'specialty', 'zip'];
  const THRESHOLD = 0.85, MIN_MARGIN = 0.03, AGREEMENT_BONUS = 0.05, EXPLAINED_CHANGE_CAP = 0.9;
  const NAME_FIELDS = ['last', 'first', 'suffix', 'specialty'];
  const LOCATION_FIELDS = ['street', 'phone', 'zip'];

  let D = null; // tables from data.js
  function setTables(tables) { D = tables; }

  /* ---------- normalisation ---------- */
  const text = (v) => (v === null || v === undefined || (typeof v === 'number' && Number.isNaN(v))) ? '' : String(v);
  const asciiFold = (s) => s.normalize('NFKD').replace(/[^\x00-\x7F]/g, '');
  const normName = (v) => asciiFold(text(v)).toLowerCase().replace(/[^a-z]/g, '');
  const has = (o, k) => Object.prototype.hasOwnProperty.call(o, k);
  const canonicalFirst = (v) => { const n = normName(v); return has(D.nicknames, n) ? D.nicknames[n] : n; };
  function normSuffix(v) {
    const raw = asciiFold(text(v)).toLowerCase().replace(/[^a-z0-9 ]/g, '').trim();
    return has(D.suffixes, raw) ? D.suffixes[raw] : normName(raw);
  }
  function normStreet(v) {
    const folded = asciiFold(text(v)).toLowerCase().replace(/'/g, '');
    const tokens = folded.replace(/[^a-z0-9 ]/g, ' ').split(/\s+/).filter(Boolean);
    return tokens.map((tok, i) => {
      if (has(D.directionals, tok)) return D.directionals[tok];
      if (i > 0 && has(D.streetAbbr, tok)) return D.streetAbbr[tok];
      return tok;
    }).join(' ');
  }
  const streetNumber = (street) => { const m = /^(\d+)/.exec(street); return m ? m[1] : ''; };
  const PHONE_EXT = /(?:ext(?:ension)?|x|#)[\s.:]*\d+\s*$/i;
  function normPhone(v) {
    const digits = text(v).replace(PHONE_EXT, '').replace(/\D/g, '');
    if (digits.length === 11 && digits[0] === '1') return digits.slice(1);
    return digits.length === 10 ? digits : '';
  }
  function normZip(v) { const d = text(v).replace(/\D/g, ''); return d.length >= 5 ? d.slice(0, 5) : ''; }

  /* raw record: object with first_name, middle_name, last_name, suffix, specialty, address, zip, phone, state, record_id, npi */
  /* "Last, First" kept in the last-name field with no first name: split it, as the Python does. */
  function splitNames(first, last) {
    const f = text(first), l = text(last);
    if (!f.trim() && l.includes(',')) {
      const i = l.indexOf(',');
      return [l.slice(i + 1), l.slice(0, i)];
    }
    return [f, l];
  }
  function prepare(r) {
    const street = normStreet(r.address);
    const [firstName, lastName] = splitNames(r.first_name, r.last_name);
    return {
      record_id: text(r.record_id), npi: text(r.npi).trim(),
      first_raw: normName(firstName), first: canonicalFirst(firstName),
      last: normName(lastName), suffix: normSuffix(r.suffix),
      middle: normName(r.middle_name).slice(0, 1),
      street, number: streetNumber(street), zip: normZip(r.zip), phone: normPhone(r.phone),
      specialty: text(r.specialty).trim().toLowerCase(), state: text(r.state).trim().toUpperCase(),
    };
  }

  /* ---------- string similarity (rapidfuzz equivalents) ---------- */
  function jaro(s1, s2) {
    const l1 = s1.length, l2 = s2.length;
    if (!l1 && !l2) return 1;
    if (!l1 || !l2) return 0;
    const bound = Math.max(0, Math.floor(Math.max(l1, l2) / 2) - 1);
    const m1 = new Array(l1).fill(false), m2 = new Array(l2).fill(false);
    let matches = 0;
    for (let i = 0; i < l1; i++) {
      const lo = Math.max(0, i - bound), hi = Math.min(l2 - 1, i + bound);
      for (let j = lo; j <= hi; j++) {
        if (!m2[j] && s1[i] === s2[j]) { m1[i] = m2[j] = true; matches++; break; }
      }
    }
    if (!matches) return 0;
    let k = 0, trans = 0;
    for (let i = 0; i < l1; i++) {
      if (!m1[i]) continue;
      while (!m2[k]) k++;
      if (s1[i] !== s2[k]) trans++;
      k++;
    }
    trans = Math.floor(trans / 2);
    return (matches / l1 + matches / l2 + (matches - trans) / matches) / 3;
  }
  function jaroWinkler(s1, s2) {
    let sim = jaro(s1, s2);
    if (sim > 0.7) {
      let p = 0; const max = Math.min(4, s1.length, s2.length);
      while (p < max && s1[p] === s2[p]) p++;
      sim += p * 0.1 * (1 - sim);
    }
    return Math.min(sim, 1);
  }
  function levenshtein(a, b) {
    let prev = Array.from({ length: b.length + 1 }, (_, i) => i);
    for (let i = 1; i <= a.length; i++) {
      const cur = [i];
      for (let j = 1; j <= b.length; j++) {
        cur[j] = Math.min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1));
      }
      prev = cur;
    }
    return prev[b.length];
  }
  function lcs(a, b) {
    let prev = new Array(b.length + 1).fill(0);
    for (let i = 1; i <= a.length; i++) {
      const cur = [0];
      for (let j = 1; j <= b.length; j++) cur[j] = a[i - 1] === b[j - 1] ? prev[j - 1] + 1 : Math.max(prev[j], cur[j - 1]);
      prev = cur;
    }
    return prev[b.length];
  }
  function indelRatio(a, b) { // 0..100, like rapidfuzz fuzz.ratio
    const total = a.length + b.length;
    if (!total) return 100;
    return 100 * (2 * lcs(a, b) / total);
  }
  function tokenSetRatio(a, b) {
    const ta = new Set(a.split(/\s+/).filter(Boolean)), tb = new Set(b.split(/\s+/).filter(Boolean));
    if (!ta.size || !tb.size) return 0;
    const sect = [...ta].filter((t) => tb.has(t)).sort();
    const dab = [...ta].filter((t) => !tb.has(t)).sort();
    const dba = [...tb].filter((t) => !ta.has(t)).sort();
    if (sect.length && (!dab.length || !dba.length)) return 100;
    const sectS = sect.join(' '), dabS = dab.join(' '), dbaS = dba.join(' ');
    const sa = (sectS + ' ' + dabS).trim(), sb = (sectS + ' ' + dbaS).trim();
    let result = indelRatio(dabS, dbaS);
    if (!sect.length) return result;
    result = Math.max(result, indelRatio(sectS, sa), indelRatio(sectS, sb), indelRatio(sa, sb));
    return result;
  }

  /* ---------- field comparisons ---------- */
  const COMPARE = {
    last: (a, b) => (!a.last || !b.last) ? null : jaroWinkler(a.last, b.last),
    first: (a, b) => {
      if (!a.first_raw || !b.first_raw) return null;
      if (a.first === b.first) return 1.0;
      if (a.first_raw.length === 1 || b.first_raw.length === 1) return a.first_raw[0] === b.first_raw[0] ? 0.85 : 0.0;
      return jaroWinkler(a.first, b.first);
    },
    street: (a, b) => {
      if (!a.street || !b.street) return null;
      let s = tokenSetRatio(a.street, b.street) / 100;
      if (a.number && b.number && a.number !== b.number) s = Math.min(s, 0.3);
      return s;
    },
    phone: (a, b) => {
      if (!a.phone || !b.phone) return null;
      if (a.phone === b.phone) return 1.0;
      return levenshtein(a.phone, b.phone) <= 2 ? 0.7 : 0.0;
    },
    suffix: (a, b) => (!a.suffix || !b.suffix) ? null : (a.suffix === b.suffix ? 1.0 : 0.0),
    specialty: (a, b) => {
      if (!a.specialty || !b.specialty) return null;
      if (a.specialty === b.specialty) return 1.0;
      return a.specialty.split(',')[0].trim() === b.specialty.split(',')[0].trim() ? 0.8 : 0.0;
    },
    zip: (a, b) => (!a.zip || !b.zip) ? null : (a.zip === b.zip ? 1.0 : 0.0),
  };

  /* A few systems store the surname in the first-name field; swap only when that is what makes the names agree. */
  const SWAP_AGREEMENT = 0.9, SWAP_DISAGREEMENT = 0.8;
  function alignNames(a, b) {
    if (!(a.first_raw && a.last && b.first_raw && b.last)) return a;
    const direct = COMPARE.last(a, b);
    if (direct === null || direct >= SWAP_DISAGREEMENT) return a;
    const swapped = Object.assign({}, a, { first_raw: a.last, first: has(D.nicknames, a.last) ? D.nicknames[a.last] : a.last, last: a.first_raw });
    const first = COMPARE.first(swapped, b), last = COMPARE.last(swapped, b);
    return (first !== null && last !== null && Math.min(first, last) >= SWAP_AGREEMENT) ? swapped : a;
  }

  function hardConflict(a, b) {
    return ['suffix', 'middle'].some((f) => a[f] && b[f] && a[f] !== b[f]);
  }
  function mean(sims, fields) {
    const present = fields.filter((f) => sims[f] !== null);
    let total = 0, weight = 0;
    for (const f of present) { total += WEIGHTS[f] * sims[f]; weight += WEIGHTS[f]; }
    return weight ? total / weight : 0;
  }
  const nameAgrees = (s) => s.last !== null && s.last >= 0.92 && (s.first === null || s.first >= 0.9);
  const nameConflicts = (s) => s.last !== null && s.last < 0.8 && s.first !== null && s.first >= 0.9;
  const placeAgrees = (s) => (s.street !== null && s.street >= 0.85) || (s.phone !== null && s.phone >= 1.0);
  function placeConflicts(s) {
    const v = [s.street, s.phone].filter((x) => x !== null);
    return v.length > 0 && !placeAgrees(s) && Math.max(...v) < 0.5;
  }

  /* Full explanation of one pair, ending in the same number as pair_score_plus. */
  function scorePair(a0, b) {
    const a = alignNames(a0, b);
    const sims = {};
    for (const f of FIELD_ORDER) sims[f] = COMPARE[f](a, b);
    let total = 0, weightSum = 0;
    for (const f of FIELD_ORDER) if (sims[f] !== null) { total += WEIGHTS[f] * sims[f]; weightSum += WEIGHTS[f]; }
    const plain = weightSum ? total / weightSum : 0;
    const out = { sims, plain, weightSum, vetoed: false, veto: null, change: null, final: plain, rule: 'plain' };
    for (const f of ['suffix', 'middle']) {
      if (a[f] && b[f] && a[f] !== b[f]) { out.vetoed = true; out.veto = f; out.final = 0; out.rule = 'veto'; return out; }
    }
    if (sims.specialty !== null && sims.specialty <= 0) { out.rule = 'specialty-differs'; return out; }
    let kind = null, explained = null;
    if (placeConflicts(sims) && nameAgrees(sims)) { kind = 'moved'; explained = mean(sims, NAME_FIELDS); }
    else if (nameConflicts(sims) && placeAgrees(sims)) {
      kind = 'renamed';
      explained = mean(sims, [...NAME_FIELDS, ...LOCATION_FIELDS].filter((f) => f !== 'last'));
    }
    if (kind === null) return out;
    const capped = Math.min(EXPLAINED_CHANGE_CAP, explained);
    out.change = { kind, explained, capped };
    if (capped > plain) { out.final = capped; out.rule = kind; } else { out.rule = 'plain-higher'; }
    return out;
  }
  const pairScorePlus = (a, b) => scorePair(a, b).final;

  /* ---------- blocking ---------- */
  function blockingKeys(row) {
    const keys = [];
    if (row.state && row.last.length >= 3) keys.push(['last3', 'same state and surname starting “' + row.last.slice(0, 3) + '”', 'last3|' + row.state + '|' + row.last.slice(0, 3)]);
    if (row.state && row.last && row.first_raw) keys.push(['initials', 'same state and initials “' + row.first_raw[0] + '. ' + row.last[0] + '.” (either order)', 'initials|' + row.state + '|' + [row.last[0], row.first_raw[0]].sort().join('')]);
    if (row.phone) keys.push(['phone', 'same phone number', 'phone|' + row.phone]);
    if (row.zip && row.number) keys.push(['address', 'same ZIP and house number', 'address|' + row.zip + '|' + row.number]);
    return keys;
  }
  const sameState = (a, b) => !(a.state && b.state && a.state !== b.state);

  class Reference {
    /* totalRows: how many rows the whole reference holds, when ``rows`` is only the
       part of it that shares a clue with the record (the live app sends just that). */
    constructor(name, rows, totalRows) {
      this.name = name;
      this.rows = rows.filter((r) => r.npi);
      this.totalRows = totalRows === undefined ? this.rows.length : totalRows;
      this.index = new Map();
      this.rows.forEach((r, i) => {
        for (const [, , k] of blockingKeys(r)) {
          let list = this.index.get(k); if (!list) this.index.set(k, list = []); list.push(i);
        }
      });
    }
    /* Everything one record goes through against this reference. */
    run(record) {
      const found = new Map(); // position -> set of clue kinds
      for (const [kind, , k] of blockingKeys(record)) {
        for (const i of this.index.get(k) || []) {
          if (!found.has(i)) found.set(i, new Set());
          found.get(i).add(kind);
        }
      }
      const positions = [...found.keys()].sort((x, y) => x - y);
      const inState = positions.filter((i) => sameState(record, this.rows[i]));
      const bestByNpi = new Map();
      for (const i of inState) {
        const detail = scorePair(record, this.rows[i]);
        const cur = bestByNpi.get(this.rows[i].npi);
        if (!cur || detail.final > cur.score) {
          bestByNpi.set(this.rows[i].npi, { npi: this.rows[i].npi, score: detail.final, row: this.rows[i], detail, clues: [...found.get(i)] });
        }
      }
      const ranked = [...bestByNpi.values()].sort((a, b) => (b.score - a.score) || (a.npi < b.npi ? -1 : a.npi > b.npi ? 1 : 0));
      const best = ranked[0] || null;
      const runnerUp = ranked.length > 1 ? ranked[1].score : 0;
      return {
        totalRows: this.totalRows, sharedClue: positions.length, sameStateCount: inState.length,
        npiCount: ranked.length, ranked,
        npi: best ? best.npi : '', score: best ? best.score : 0, margin: best ? best.score - runnerUp : 0,
      };
    }
  }

  /* ---------- ensemble ---------- */
  function combine(results) { // results: [{name, npi, score, margin}]
    const support = new Map(), margins = new Map();
    for (const r of results) {
      if (!r.npi) continue;
      if (!support.has(r.npi)) { support.set(r.npi, []); margins.set(r.npi, []); }
      support.get(r.npi).push(r.score); margins.get(r.npi).push(r.margin);
    }
    if (!support.size) return { npi: '', score: 0, margin: 0, totals: [], backing: 0 };
    const totals = [...support.entries()].map(([npi, scores]) => ({
      npi, scores, agree: scores.length,
      total: Math.min(1.0, Math.max(...scores) + AGREEMENT_BONUS * (scores.length - 1)),
    })).sort((a, b) => (b.total - a.total) || (a.npi < b.npi ? -1 : 1));
    const top = totals[0], runnerUp = totals.length > 1 ? totals[1].total : 0;
    const backing = Math.min(...margins.get(top.npi));
    return { npi: top.npi, score: top.total, margin: Math.min(top.total - runnerUp, backing), totals, backing, lead: top.total - runnerUp };
  }

  const decide = (p, threshold, minMargin) => !!(p.npi && p.score >= threshold && p.margin >= minMargin);

  function buildMatcher(registryRows, poolRows, totals) {
    const withRaw = (r) => { const p = prepare(r); p.raw = r; return p; };
    const t = totals || {};
    const registry = new Reference('registry', registryRows.map(withRaw), t.registry);
    const pool = new Reference('pool', poolRows.map(withRaw), t.pool);
    return {
      registry, pool,
      predict(raw) {
        const record = prepare(raw);
        const reg = registry.run(record), pl = pool.run(record);
        const ens = combine([{ name: 'registry', ...reg }, { name: 'pool', ...pl }]);
        return { record, registry: reg, pool: pl, ensemble: ens };
      },
    };
  }

  function isValidNpi(value) {
    const npi = text(value).trim();
    if (npi.length !== 10 || !/^\d+$/.test(npi) || !'12'.includes(npi[0])) return false;
    let total = 0;
    [...('80840' + npi.slice(0, -1))].reverse().forEach((ch, pos) => {
      let d = Number(ch); if (pos % 2 === 0) { d *= 2; if (d > 9) d -= 9; } total += d;
    });
    return String((10 - total % 10) % 10) === npi[npi.length - 1];
  }

  root.NPIEngine = {
    WEIGHTS, FIELD_ORDER, THRESHOLD, MIN_MARGIN, AGREEMENT_BONUS, EXPLAINED_CHANGE_CAP,
    setTables, prepare, normName, normStreet, normPhone, normSuffix, canonicalFirst, scorePair, pairScorePlus,
    combine, decide, buildMatcher, isValidNpi, jaroWinkler, tokenSetRatio, levenshtein, blockingKeys,
  };
})(typeof window !== 'undefined' ? window : globalThis);
