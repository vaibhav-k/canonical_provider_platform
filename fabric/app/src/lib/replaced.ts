/** Which records an upload would replace, so the sender can see them first. */
import type { Api, HeldRecord } from '../services/api';
import type { Part } from './compare';
import type { UploadRecord } from './records';

export interface Replaced {
  record_id: string;
  /** What is held, or waiting to run, under this id now. */
  now: HeldRecord;
  /** Whether `now` was uploaded and no run has taken it in yet. */
  waiting: boolean;
  /** What the file would put there instead. */
  next: HeldRecord;
}

const AT_A_TIME = 100;

const SHOWN = ['name', 'address', 'city', 'state', 'source_system', 'source_date'] as const;

/** Values left off the line unless they change. */
const DETAILS = {
  quality_tier: 'Quality tier',
  npi: 'NPI',
  credential: 'Credential',
  specialty: 'Specialty',
  suite: 'Suite',
  zip: 'ZIP',
  phone: 'Phone',
  hours: 'Hours',
  accepting_new_patients: 'Accepting new patients',
};

export interface Shown extends Part {
  label?: string;
}

/** Both sides of a replacement, value by value, with those that differ marked. */
export function changes(now: HeldRecord, next: HeldRecord): { now: Shown[]; next: Shown[] } {
  const fields = SHOWN.filter((f) => now[f] || next[f]);
  const values = (record: HeldRecord) =>
    JSON.parse(record.details || '{}') as Record<string, string>;
  const [was, will] = [values(now), values(next)];
  // A record published without details cannot say what of them changes.
  const changed = now.details
    ? Object.entries(DETAILS).filter(([f]) => (was[f] ?? '') !== (will[f] ?? ''))
    : [];
  const side = (record: HeldRecord, others: Record<string, string>): Shown[] => [
    ...fields.map((f) => ({ text: record[f] || '—', differs: now[f] !== next[f] })),
    ...changed.map(([f, label]) => ({ label, text: others[f] || '—', differs: true })),
  ];
  return { now: side(now, was), next: side(next, will) };
}

function asHeld(row: UploadRecord): HeldRecord {
  const text = (column: string) => row[column]?.trim() ?? '';
  return {
    record_id: text('record_id'),
    name: ['first_name', 'middle_name', 'last_name', 'suffix']
      .map(text)
      .filter(Boolean)
      .join(' '),
    address: text('address'),
    city: text('city'),
    state: text('state'),
    source_system: text('source_system'),
    source_date: text('source_date'),
    details: JSON.stringify(
      Object.fromEntries(
        Object.keys(DETAILS)
          .map((column) => [column, text(column)])
          .filter(([, value]) => value),
      ),
    ),
  };
}

export async function findReplaced(api: Api, rows: UploadRecord[]): Promise<Replaced[]> {
  const sent = new Map<string, UploadRecord>();
  for (const row of rows) {
    const id = row.record_id?.trim();
    if (id && !sent.has(id)) sent.set(id, row);
  }
  const ids = [...sent.keys()];
  const held = new Map<string, HeldRecord>();
  for (let at = 0; at < ids.length; at += AT_A_TIME) {
    for (const record of await api.sourceRecords(ids.slice(at, at + AT_A_TIME))) {
      held.set(record.record_id, record);
    }
  }
  const waiting = new Map(
    (await api.waitingRecords()).map(asHeld).map((r) => [r.record_id, r]),
  );
  return ids.flatMap((record_id) => {
    const now = waiting.get(record_id) ?? held.get(record_id);
    const row = sent.get(record_id);
    return now && row
      ? [{ record_id, now, waiting: waiting.has(record_id), next: asHeld(row) }]
      : [];
  });
}
