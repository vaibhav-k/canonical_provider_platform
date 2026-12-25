import { describe, expect, it } from 'vitest';

import { findReplaced } from '../src/lib/replaced';
import type { HeldRecord } from '../src/services/api';
import { fakeApi } from './fake';

const held = (record_id: string): HeldRecord => ({
  record_id,
  name: 'Old Name',
  address: '1 Old Road',
  city: 'Austin',
  state: 'TX',
  source_system: 'SRC001',
  source_date: '2026-01-01',
});

describe('findReplaced', () => {
  it('gives nothing when every record id is new', async () => {
    const api = fakeApi();
    api.held = [held('A')];
    expect(await findReplaced(api, [{ record_id: 'B' }])).toEqual([]);
  });

  it('pairs a row with the record it would replace', async () => {
    const api = fakeApi();
    api.held = [held('A')];
    const row = { record_id: ' A ', first_name: 'New', last_name: 'Name' };
    const [found, ...rest] = await findReplaced(api, [row, { record_id: '' }]);
    expect(rest).toEqual([]);
    expect(found.now).toEqual(held('A'));
    expect(found.waiting).toBe(false);
    expect(found.next.name).toBe('New Name');
  });

  it('matches the id exactly, whatever the database collation returns', async () => {
    const api = fakeApi();
    api.sourceRecords = () => Promise.resolve([held('a')]);
    expect(await findReplaced(api, [{ record_id: 'A' }])).toEqual([]);
  });

  it('asks about at most 100 ids at a time', async () => {
    const api = fakeApi();
    const sizes: number[] = [];
    api.sourceRecords = (ids) => {
      sizes.push(ids.length);
      return Promise.resolve([]);
    };
    await findReplaced(
      api,
      Array.from({ length: 250 }, (_, i) => ({ record_id: `R${i}` })),
    );
    expect(sizes).toEqual([100, 100, 50]);
  });

  it('counts a record uploaded but not yet run, over the one already held', async () => {
    const api = fakeApi();
    api.held = [held('A')];
    api.waiting = [
      {
        record_id: 'A',
        first_name: 'Sent',
        last_name: 'Earlier',
        address: '2 New Road',
        source_system: 'UPLOAD',
      },
    ];
    const [found] = await findReplaced(api, [{ record_id: 'A' }]);
    expect(found.waiting).toBe(true);
    expect(found.now.name).toBe('Sent Earlier');
    expect(found.now.address).toBe('2 New Road');
  });
});
