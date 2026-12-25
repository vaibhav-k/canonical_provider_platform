import { describe, expect, it } from 'vitest';

import {
  decisionFor,
  describeChoice,
  errorText,
  latest,
  newestFirst,
  parseCandidates,
  uploadedIds,
  waiting,
} from '../src/lib/review';
import { fakeApi } from './fake';

const item = { item_id: 'R1' };

describe('decisionFor', () => {
  it('gives nothing until a choice is made', () => {
    expect(decisionFor(item, '', 'a note')).toBeUndefined();
  });

  it('records a match to the chosen NPI', () => {
    expect(decisionFor(item, '1234567893', ' same office ')).toEqual({
      item_id: 'R1',
      decision: 'match',
      chosen_id: '1234567893',
      note: 'same office',
    });
  });

  it('records a new provider with no NPI', () => {
    expect(decisionFor(item, 'new', '')).toEqual({
      item_id: 'R1',
      decision: 'new_provider',
      chosen_id: '',
      note: '',
    });
  });
});

describe('parseCandidates', () => {
  it('reads the stored list', () => {
    const json = '[{"npi":"1","name":"A B","address":"x","deactivated":false}]';
    expect(parseCandidates(json)).toEqual([
      { npi: '1', name: 'A B', address: 'x', deactivated: false },
    ]);
  });

  it('gives an empty list for text that is not a list', () => {
    expect(parseCandidates('nonsense')).toEqual([]);
    expect(parseCandidates('{}')).toEqual([]);
  });
});

describe('waiting', () => {
  const items = [{ item_id: 'R1' }, { item_id: 'R2' }, { item_id: 'R3' }];

  it('leaves out items already decided and keeps refused ones with the reason', () => {
    const decisions = [
      { item_id: 'R1', error: null },
      { item_id: 'R2', error: 'that NPI is deactivated' },
    ];
    expect(waiting(items, decisions)).toEqual([
      { item_id: 'R2', refused: 'that NPI is deactivated' },
      { item_id: 'R3', refused: '' },
    ]);
  });
});

describe('errorText', () => {
  it('explains a duplicate decision', () => {
    expect(errorText(new Error("Violation of PRIMARY KEY constraint 'x'"))).toBe(
      'Someone already decided this item.',
    );
    expect(errorText(new Error('Cannot insert duplicate key in object'))).toBe(
      'Someone already decided this item.',
    );
  });

  it('passes other messages through', () => {
    expect(errorText(new Error('Network down'))).toBe('Network down');
    expect(errorText('boom')).toBe('boom');
  });
});

describe('describeChoice', () => {
  const candidates =
    '[{"npi":"1234567893","name":"Ada Lee","address":"x","deactivated":false}]';

  it('names the chosen provider', () => {
    const item = { name: 'A Lee', candidates };
    expect(describeChoice(item, '1234567893')).toBe(
      'A Lee → Ada Lee, NPI 1234567893',
    );
  });

  it('says when the record becomes a new provider', () => {
    expect(describeChoice({ name: 'A Lee', candidates }, 'new')).toBe(
      'A Lee → a new provider',
    );
  });
});

describe('latest', () => {
  it('lists the newest decisions first, up to the number asked', () => {
    const decisions = [
      { item_id: 'R1', decided_at: '2026-12-20T10:00:00Z' },
      { item_id: 'R2', decided_at: '2026-12-22T10:00:00Z' },
      { item_id: 'R3', decided_at: '2026-12-21T10:00:00Z' },
    ];
    expect(latest(decisions, 2).map((d) => d.item_id)).toEqual(['R2', 'R3']);
  });
});

describe('newestFirst', () => {
  const items = ['R1', 'R2', 'U1', 'U2'].map((item_id) => ({ item_id }));
  const ids = (uploaded: string[]) => newestFirst(items, uploaded).map((i) => i.item_id);

  it('puts uploaded records first, in the order given, and keeps the rest', () => {
    expect(ids(['U2', 'U1'])).toEqual(['U2', 'U1', 'R1', 'R2']);
  });

  it('places a record by its newest upload', () => {
    expect(ids(['R2', 'U1', 'R2'])).toEqual(['R2', 'U1', 'R1', 'U2']);
  });

  it('changes nothing without uploads', () => {
    expect(ids([])).toEqual(['R1', 'R2', 'U1', 'U2']);
  });
});

describe('uploadedIds', () => {
  const row = (upload_id: string, record_id: string, error?: string) => ({
    upload_id,
    row_no: 1,
    payload: JSON.stringify({ record_id }),
    error,
  });

  it('lists accepted records, newest upload first', async () => {
    const api = fakeApi();
    api.uploadList = () => Promise.resolve(['new', 'old']);
    const rows = {
      new: [row('new', 'B'), row('new', 'X', 'refused'), { ...row('new', ''), payload: 'junk' }],
      old: [row('old', 'A')],
    };
    api.rowsOf = (id) => Promise.resolve(rows[id as 'new' | 'old']);
    expect(await uploadedIds(api)).toEqual(['B', 'A']);
  });

  it('reads only the 20 newest uploads', async () => {
    const api = fakeApi();
    api.uploadList = () => Promise.resolve(Array.from({ length: 25 }, (_, i) => `u${i}`));
    const read: string[] = [];
    api.rowsOf = (id) => {
      read.push(id);
      return Promise.resolve([]);
    };
    await uploadedIds(api);
    expect(read).toHaveLength(20);
  });
});
