import { describe, expect, it } from 'vitest';

import { plainError, plainRunMessage } from '../src/lib/errors';
import { errorText, matching, pageOf } from '../src/lib/review';
import { buildFilter, emptySearch, oneEach } from '../src/lib/search';

describe('search by NPI', () => {
  it('matches the start of an NPI', () => {
    expect(buildFilter({ ...emptySearch, npi: ' 125583 ' })).toEqual({
      npi: { startsWith: '125583' },
    });
  });
});

describe('oneEach', () => {
  const site = (provider_id: string, location_id: string) => ({ provider_id, location_id });

  it('gives one row per provider, in order, counting the other addresses', () => {
    expect(oneEach([site('a', '1'), site('b', '2'), site('a', '3')])).toEqual([
      { site: site('a', '1'), more: 1 },
      { site: site('b', '2'), more: 0 },
    ]);
  });
});

describe('matching', () => {
  const items = [
    { item_id: 'R1', name: 'Ann Lee', city: 'Austin', state: 'TX', reason: 'no NPI', npi: '' },
    { item_id: 'R2', name: 'Bo Diaz', city: 'Tulsa', state: 'OK', reason: 'two owners', npi: '' },
  ];

  it('keeps every item for a blank filter', () => {
    expect(matching(items, '  ')).toEqual(items);
  });

  it('looks in the name, city, state, reason and record ID, ignoring case', () => {
    for (const text of ['diaz', 'TULSA', 'ok', 'two own', 'r2']) {
      expect(matching(items, text).map((i) => i.item_id)).toEqual(['R2']);
    }
  });
});

describe('pageOf', () => {
  const items = Array.from({ length: 45 }, (_, i) => i);

  it('returns twenty at a time and says which', () => {
    expect(pageOf(items, 1, 20)).toMatchObject({ page: 1, pages: 3, from: 21, to: 40 });
    expect(pageOf(items, 2, 20).rows).toEqual([40, 41, 42, 43, 44]);
  });

  it('stays on the last page when the list shrinks', () => {
    expect(pageOf(items.slice(0, 5), 2, 20)).toMatchObject({ page: 0, pages: 1, from: 1, to: 5 });
    expect(pageOf([], 0, 20)).toMatchObject({ page: 0, pages: 1, from: 0, to: 0 });
  });
});

describe('plain errors', () => {
  it('says permission is missing', () => {
    const raw = 'The INSERT permission was denied on the object decision, schema app.';
    expect(plainError(raw)).toBe('You do not have permission to do this.');
    expect(errorText(new Error(raw))).toBe('You do not have permission to do this.');
  });

  it('says the database refused, when that is all it reports', () => {
    expect(plainError('While processing your request the database ran into an error.')).toBe(
      'The database refused this. You may not have permission to do it.',
    );
  });

  it('says the server could not be reached', () => {
    expect(plainError('Failed to fetch')).toBe(
      'Could not reach the server. Check your connection and try again.',
    );
  });

  it('hides file paths and database internals', () => {
    for (const raw of [
      "[Errno 2] No such file or directory: '/lakehouse/default/Files/app/data/registry.csv'",
      'C:\\work\\app\\runs\\x.csv is missing',
      "('42000', '[42000] [Microsoft][ODBC Driver 18 for SQL Server] bad')",
    ]) {
      expect(plainError(raw)).toBe('Something went wrong on the server.');
      expect(plainRunMessage(raw)).toBe(
        'The run stopped on an error. Open 05_app_job in Fabric Monitor for the details.',
      );
    }
  });

  it('keeps messages that are already plain', () => {
    expect(plainError('Fabric refused to start the notebook (403)')).toBe(
      'Fabric refused to start the notebook (403)',
    );
    expect(plainRunMessage('3 rows accepted, 0 rejected')).toBe('3 rows accepted, 0 rejected');
  });
});
