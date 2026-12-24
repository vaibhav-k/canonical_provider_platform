import { describe, expect, it } from 'vitest';

import { RECORD_COLUMNS, parseRecords, template } from '../src/lib/records';
import columns from './columns.json';

const header = RECORD_COLUMNS.join(',');
const line = (values: Partial<Record<string, string>>) =>
  RECORD_COLUMNS.map((c) => values[c] ?? '').join(',');

describe('RECORD_COLUMNS', () => {
  it('matches the columns the Python job reads', () => {
    expect(RECORD_COLUMNS).toEqual(columns);
  });
});

describe('parseRecords', () => {
  it('reads a good file', () => {
    const text = `${header}\r\n${line({ record_id: 'U1', last_name: 'Lee' })}\r\n`;
    const result = parseRecords(text);
    expect(result.error).toBe('');
    expect(result.rows).toHaveLength(1);
    expect(result.rows[0]).toMatchObject({ record_id: 'U1', last_name: 'Lee', npi: '' });
  });

  it('strips a byte-order mark and reads quoted commas, quotes and line breaks', () => {
    const address = '"1 Main St, ""Rear""\nBuilding 2"';
    const result = parseRecords(`\uFEFF${header}\n${line({ address })}`);
    expect(result.rows[0]?.address).toBe('1 Main St, "Rear"\nBuilding 2');
  });

  it('names a missing column', () => {
    const short = RECORD_COLUMNS.filter((c) => c !== 'zip').join(',');
    expect(parseRecords(`${short}\nx`).error).toBe(
      'The first line must be the template header. Missing: zip.',
    );
  });

  it('refuses columns out of order', () => {
    const swapped = [...RECORD_COLUMNS].reverse().join(',');
    expect(parseRecords(`${swapped}\nx`).error).toBe(
      'The first line must be the template header.',
    );
  });

  it('refuses a file with no rows', () => {
    expect(parseRecords(`${header}\n\n`).error).toBe('The file has no rows.');
    expect(parseRecords('').error).toBe('The first line must be the template header.');
  });

  it('refuses a row with the wrong number of values', () => {
    expect(parseRecords(`${header}\na,b`).error).toBe(
      `Row 1 has 2 values; ${RECORD_COLUMNS.length} are needed.`,
    );
  });

  it('refuses an unclosed quote', () => {
    expect(parseRecords(`${header}\n"abc`).error).toBe('A quoted value is never closed.');
  });

  it('takes 1,000 rows and refuses 1,001', () => {
    const rows = (n: number) => Array.from({ length: n }, () => line({ record_id: 'U' })).join('\n');
    expect(parseRecords(`${header}\n${rows(1000)}`).rows).toHaveLength(1000);
    expect(parseRecords(`${header}\n${rows(1001)}`).error).toBe(
      'The file has more than 1,000 rows.',
    );
  });

  it('refuses a row too long to store', () => {
    const long = 'x'.repeat(4000);
    expect(parseRecords(`${header}\n${line({ address: long })}`).error).toBe(
      'Row 1 is too long to store.',
    );
  });

  it('offers a template that it reads back', () => {
    expect(parseRecords(template).error).toBe('');
  });
});
