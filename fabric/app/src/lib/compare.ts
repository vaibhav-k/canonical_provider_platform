/** How a candidate's field compares with the record's, to show a reviewer. */

export type Field = 'name' | 'npi' | 'address' | 'phone' | 'specialty';
export type Verdict = 'same' | 'close' | 'different';

const digits = (text: string) => text.replace(/\D/g, '');

/** Whether the tenth digit is the check digit of the first nine (with prefix 80840). */
export function validNpi(npi: string): boolean {
  if (!/^\d{10}$/.test(npi)) return false;
  let total = 24; // what the prefix 80840 adds
  for (let i = 0; i < 9; i += 1) {
    const n = Number(npi[i]) * (i % 2 === 0 ? 2 : 1);
    total += n > 9 ? n - 9 : n;
  }
  return (10 - (total % 10)) % 10 === Number(npi[9]);
}

/** Positions that differ between two strings of one length. */
function unequal(a: string, b: string): number[] {
  return [...a].flatMap((c, i) => (c === b[i] ? [] : [i]));
}

/** One wrong digit, or two neighbours swapped. */
function slip(a: string, b: string): boolean {
  if (a.length !== b.length) return false;
  const [first, second, more] = unequal(a, b);
  if (first === undefined || more !== undefined) return false;
  return second === undefined || (second === first + 1 && a[first] === b[second] && a[second] === b[first]);
}

const words = (text: string): string[] => text.toLowerCase().match(/[\p{L}\p{N}]+/gu) ?? [];

/** Whether one character added, removed or changed turns one into the other. */
function oneEdit(a: string, b: string): boolean {
  let start = 0;
  while (start < a.length && a[start] === b[start]) start += 1;
  let end = 0;
  while (end < Math.min(a.length, b.length) - start && a[a.length - 1 - end] === b[b.length - 1 - end]) end += 1;
  return Math.max(a.length, b.length) - start - end <= 1;
}

function names(record: string, candidate: string): Verdict {
  const [a, b] = [words(record), words(candidate)];
  if (a.join(' ') === b.join(' ')) return 'same';
  // Part of the name is missing, or one letter is off.
  return a.every((w) => b.includes(w)) || oneEdit(a.join(' '), b.join(' ')) ? 'close' : 'different';
}

function addresses(record: string, candidate: string): Verdict {
  const bare = (text: string) => words(text.replace(/[\s,]+\d{5}(-?\d{4})?\s*$/, ''));
  const [a, b] = [bare(record), bare(candidate)];
  if (a.join(' ') === b.join(' ')) return 'same';
  // The same house number and state, with most of the words shared.
  const shared = a.filter((w) => b.includes(w)).length;
  return a[0] === b[0] && a.at(-1) === b.at(-1) && shared >= a.length * 0.6 ? 'close' : 'different';
}

/** Undefined when either side has no value. */
export function compare(field: Field, record?: string, candidate?: string): Verdict | undefined {
  if (!record || !candidate) return undefined;
  if (field === 'npi' || field === 'phone') {
    const [a, b] = [digits(record), digits(candidate)];
    if (a === b) return 'same';
    return slip(a, b) ? 'close' : 'different';
  }
  if (field === 'name') return names(record, candidate);
  if (field === 'address') return addresses(record, candidate);
  const [a, b] = [record.toLowerCase(), candidate.toLowerCase()];
  if (a === b) return 'same';
  return a.split(',')[0] === b.split(',')[0] ? 'close' : 'different';
}

export interface Part {
  text: string;
  differs: boolean;
}

/** The candidate's number as written, split where its digits differ from the record's. */
export function differing(record: string, candidate: string): Part[] {
  const [a, b] = [digits(record), digits(candidate)];
  if (a.length !== b.length) return [{ text: candidate, differs: false }];
  const wrong = new Set(unequal(a, b));
  const parts: Part[] = [];
  let at = 0;
  for (const c of candidate) {
    const differs = /\d/.test(c) && wrong.has(at++);
    const last = parts.at(-1);
    if (last && last.differs === differs) last.text += c;
    else parts.push({ text: c, differs });
  }
  return parts;
}

const FIELDS: Field[] = ['name', 'npi', 'address', 'phone', 'specialty'];
const LABELS: [Verdict | undefined, string][] = [
  ['same', 'Agrees'],
  ['close', 'Close'],
  ['different', 'Conflicts'],
  [undefined, 'Not compared'],
];

/** The fields of one candidate, sorted by how they compare: the reasons for and against it. */
export function summarise(
  record: Partial<Record<Field, string>>,
  candidate: Partial<Record<Field, string>>,
): string {
  const found = FIELDS.map((field) => ({
    name: field === 'npi' ? 'NPI' : field,
    verdict: compare(field, record[field], candidate[field]),
  }));
  return LABELS.flatMap(([verdict, label]) => {
    const names = found.filter((f) => f.verdict === verdict).map((f) => f.name);
    return names.length ? [`${label}: ${names.join(', ')}`] : [];
  }).join(' · ');
}

const SUFFIXES = new Set(['jr', 'sr', 'iii']);
// Shorter words are initials or too common to tell people apart.
const named = (text: string) => words(text).filter((w) => w.length > 2 && !SUFFIXES.has(w));

/** Jaro-Winkler similarity, from 0 to 1, as the matching code uses for names. */
function similarity(a: string, b: string): number {
  const window = Math.max(Math.floor(Math.max(a.length, b.length) / 2) - 1, 0);
  const used = new Set<number>();
  const found: string[] = [];
  [...a].forEach((c, i) => {
    for (let j = Math.max(i - window, 0); j <= Math.min(i + window, b.length - 1); j += 1) {
      if (b[j] === c && !used.has(j)) {
        used.add(j);
        found.push(c);
        return;
      }
    }
  });
  const matches = found.length;
  if (!matches) return 0;
  const other = [...b].filter((_, j) => used.has(j));
  const swapped = found.filter((c, i) => c !== other[i]).length / 2;
  const jaro = (matches / a.length + matches / b.length + (matches - swapped) / matches) / 3;
  let prefix = 0;
  while (prefix < 4 && a[prefix] !== undefined && a[prefix] === b[prefix]) prefix += 1;
  return jaro + prefix * 0.1 * (1 - jaro);
}

/**
 * Whether any of the candidate's names appears in the record's, allowing typos and
 * swapped fields. True when either side has too little to go on.
 */
export function sharesName(record: string, candidate: string): boolean {
  const [a, b] = [named(record), named(candidate)];
  if (!a.length || !b.length) return true;
  return a.some((x) => b.some((y) => similarity(x, y) >= 0.85));
}
