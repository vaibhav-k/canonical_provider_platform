/** Upload files: the same columns as the Python job's `RECORD_COLUMNS`. */
export const RECORD_COLUMNS = [
  'record_id',
  'source_system',
  'quality_tier',
  'npi',
  'first_name',
  'middle_name',
  'last_name',
  'suffix',
  'credential',
  'specialty',
  'address',
  'suite',
  'city',
  'state',
  'zip',
  'phone',
  'source_date',
  'hours',
  'accepting_new_patients',
];

export type UploadRecord = Record<string, string>;

export interface Parsed {
  rows: UploadRecord[];
  error: string;
}

const MOST_ROWS = 1000;
// The width of app.upload_row.payload.
const LONGEST_PAYLOAD = 4000;
const BAD_HEADER = 'The first line must be the template header.';

export const template =
  `${RECORD_COLUMNS.join(',')}\n` +
  'U-0001,demo_upload,B,,Jordan,,Lee,,MD,Family Medicine,' +
  '100 Main Street,,Austin,TX,78701,5125550100,2026-12-01,Mon-Fri 08:00-17:00,Y\n';

/** Split CSV text into lines of values; quoted values may hold commas and breaks. */
function cells(text: string): string[][] | undefined {
  const lines: string[][] = [];
  let line: string[] = [];
  let value = '';
  let quoted = false;
  for (let i = 0; i < text.length; i += 1) {
    const c = text[i];
    if (quoted) {
      if (c !== '"') value += c;
      else if (text[i + 1] === '"') value += text[++i];
      else quoted = false;
    } else if (c === '"') quoted = true;
    else if (c === ',') {
      line.push(value);
      value = '';
    } else if (c === '\n') {
      lines.push([...line, value]);
      line = [];
      value = '';
    } else if (c !== '\r') value += c;
  }
  if (quoted) return undefined;
  lines.push([...line, value]);
  return lines.filter((values) => values.some((v) => v.trim()));
}

const fail = (error: string): Parsed => ({ rows: [], error });

export function parseRecords(text: string): Parsed {
  const lines = cells(text.replace(/^\uFEFF/, ''));
  if (!lines) return fail('A quoted value is never closed.');
  const [header = [], ...body] = lines;
  const names = header.map((h) => h.trim());
  if (names.join(',') !== RECORD_COLUMNS.join(',')) {
    const missing = RECORD_COLUMNS.filter((c) => !names.includes(c));
    const some = missing.length > 0 && missing.length < RECORD_COLUMNS.length;
    return fail(some ? `${BAD_HEADER} Missing: ${missing.join(', ')}.` : BAD_HEADER);
  }
  if (!body.length) return fail('The file has no rows.');
  if (body.length > MOST_ROWS) return fail('The file has more than 1,000 rows.');
  const rows: UploadRecord[] = [];
  for (const [index, values] of body.entries()) {
    const number = index + 1;
    if (values.length !== RECORD_COLUMNS.length) {
      return fail(
        `Row ${number} has ${values.length} values; ${RECORD_COLUMNS.length} are needed.`,
      );
    }
    const row = Object.fromEntries(RECORD_COLUMNS.map((c, i) => [c, values[i] ?? '']));
    if (JSON.stringify(row).length > LONGEST_PAYLOAD) {
      return fail(`Row ${number} is too long to store.`);
    }
    rows.push(row);
  }
  return { rows, error: '' };
}
