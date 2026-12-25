import { describe, expect, it } from 'vitest';

import { changes, findReplaced } from '../src/lib/replaced';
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
  details: '{"npi":"1234567893","phone":"5125550100"}',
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

describe('changes', () => {
  it('marks on both sides only the values that differ', () => {
    const next = { ...held('A'), address: '2 New Road', source_date: '2026-02-01' };
    const found = changes(held('A'), next);
    const marked = (parts: typeof found.now) => parts.filter((p) => p.differs).map((p) => p.text);
    expect(marked(found.now)).toEqual(['1 Old Road', '2026-01-01']);
    expect(marked(found.next)).toEqual(['2 New Road', '2026-02-01']);
    expect(found.next.map((p) => p.text)).toEqual(['Old Name', '2 New Road', 'Austin', 'TX', 'SRC001', '2026-02-01']);
  });

  it('shows a dash for a value one side lacks, and leaves out what both lack', () => {
    const found = changes(held('A'), { ...held('A'), state: '' });
    expect(found.next[3]).toEqual({ text: '—', differs: true });
    expect(changes({ ...held('A'), city: '' }, { ...held('A'), city: '' }).now).toHaveLength(5);
  });
});

describe('changes to values not on the line', () => {
  const next = { ...held('A'), details: '{"npi":"1234567893","phone":"5125550199","credential":"MD"}' };

  it('adds only those that differ, with a label', () => {
    const found = changes(held('A'), next);
    expect(found.next.slice(6)).toEqual([
      { label: 'Credential', text: 'MD', differs: true },
      { label: 'Phone', text: '5125550199', differs: true },
    ]);
    expect(found.now.slice(6).map((p) => p.text)).toEqual(['—', '5125550100']);
  });

  it('says nothing about them for a record held without them', () => {
    expect(changes({ ...held('A'), details: '' }, next).next).toHaveLength(6);
  });

  it('keeps them for a row being uploaded, trimmed', async () => {
    const api = fakeApi();
    api.held = [held('A')];
    const [found] = await findReplaced(api, [{ record_id: 'A', phone: ' 5125550199 ', zip: '' }]);
    expect(JSON.parse(found.next.details)).toEqual({ phone: '5125550199' });
  });
});
