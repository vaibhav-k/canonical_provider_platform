import { plainError } from './errors';
import type { Api, Decided, NewDecision } from '../services/api';

export interface Candidate {
  npi: string;
  name: string;
  address: string;
  /** Absent on items published before 0.7.3. */
  phone?: string;
  specialty?: string;
  deactivated: boolean;
  /** Absent on items published before 0.7.4. */
  score?: number;
  /** The model's confidence, on the one candidate it picked. */
  ai?: string;
}

/** The candidate value that means "none of these: a new provider". */
export const NEW_PROVIDER = 'new';

export function decisionFor(
  item: { item_id: string },
  choice: string,
  note: string,
): NewDecision | undefined {
  if (!choice) return undefined;
  const isNew = choice === NEW_PROVIDER;
  return {
    item_id: item.item_id,
    decision: isNew ? 'new_provider' : 'match',
    chosen_id: isNew ? '' : choice,
    note: note.trim(),
  };
}

export function parseCandidates(json: string): Candidate[] {
  try {
    const value: unknown = JSON.parse(json);
    return Array.isArray(value) ? (value as Candidate[]) : [];
  } catch {
    return [];
  }
}

/** One line saying what a choice will do, to read before applying it. */
export function describeChoice(
  item: { name: string; candidates: string },
  choice: string,
): string {
  if (choice === NEW_PROVIDER) return `${item.name} → a new provider`;
  const chosen = parseCandidates(item.candidates).find((c) => c.npi === choice);
  return `${item.name} → ${chosen?.name ?? 'the provider'}, NPI ${choice}`;
}

/** The newest decisions first. */
export function latest<T extends { decided_at?: string | Date }>(
  decisions: T[],
  count: number,
): T[] {
  const when = (d: T) => new Date(d.decided_at ?? 0).getTime();
  return [...decisions].sort((a, b) => when(b) - when(a)).slice(0, count);
}

// Older uploads keep their place by record ID.
const NEWEST_UPLOADS = 20;

function recordId(payload: string): string {
  try {
    return (JSON.parse(payload) as { record_id?: string }).record_id?.trim() ?? '';
  } catch {
    return '';
  }
}

/** The IDs of accepted records in the newest uploads, newest upload first. */
export async function uploadedIds(api: Api): Promise<string[]> {
  const uploads = (await api.uploadList()).slice(0, NEWEST_UPLOADS);
  const rows = await Promise.all(uploads.map((id) => api.rowsOf(id)));
  return rows
    .flat()
    .filter((row) => !row.error)
    .map((row) => recordId(row.payload))
    .filter(Boolean);
}

/** Uploaded items first, in the order of `uploaded`; the others keep their order. */
export function newestFirst<T extends { item_id: string }>(
  items: T[],
  uploaded: string[],
): T[] {
  const place = new Map<string, number>();
  uploaded.forEach((id, index) => {
    if (!place.has(id)) place.set(id, index);
  });
  const of = (item: T) => place.get(item.item_id) ?? uploaded.length;
  return [...items].sort((a, b) => of(a) - of(b));
}

/** Items still needing a decision, each with why an earlier one was refused. */
export function waiting<T extends { item_id: string }>(
  items: T[],
  decisions: Decided[],
): (T & { refused: string })[] {
  const decided = new Map(decisions.map((d) => [d.item_id, d.error ?? '']));
  return items
    .filter((item) => decided.get(item.item_id) !== '')
    .map((item) => ({ ...item, refused: decided.get(item.item_id) ?? '' }));
}

export function errorText(error: unknown): string {
  const message = error instanceof Error ? error.message : String(error);
  if (/duplicate key|PRIMARY KEY constraint/i.test(message)) {
    return 'Someone already decided this item.';
  }
  return plainError(message);
}

const SEARCHED = ['item_id', 'name', 'npi', 'address', 'city', 'state', 'reason'] as const;

/** The items with the text in any of the fields a reviewer would look by. */
export function matching<T extends Partial<Record<(typeof SEARCHED)[number], string>>>(
  items: T[],
  text: string,
): T[] {
  const wanted = text.trim().toLowerCase();
  if (!wanted) return items;
  return items.filter((item) =>
    SEARCHED.some((field) => item[field]?.toLowerCase().includes(wanted)),
  );
}

/** One page of a list, counted from 0, kept inside the pages that exist. */
export function pageOf<T>(items: T[], asked: number, size: number) {
  const pages = Math.max(1, Math.ceil(items.length / size));
  const page = Math.min(Math.max(0, asked), pages - 1);
  const rows = items.slice(page * size, (page + 1) * size);
  const from = rows.length ? page * size + 1 : 0;
  return { rows, page, pages, from, to: page * size + rows.length };
}
