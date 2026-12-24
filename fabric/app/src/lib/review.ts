import type { Decided, NewDecision } from '../services/api';

export interface Candidate {
  npi: string;
  name: string;
  address: string;
  deactivated: boolean;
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
  return message;
}
