import { describe, expect, it } from 'vitest';

import { decisionFor, errorText, parseCandidates, waiting } from '../src/lib/review';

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
