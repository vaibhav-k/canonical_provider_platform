import { describe, expect, it } from 'vitest';

import { LONG_WAIT, needsRun, unapplied } from '../src/lib/jobs';

const job = (status: string) => ({ job_id: 'j1', kind: 'refresh', status, message: '' });
const items = [{ item_id: 'A' }, { item_id: 'B' }];

describe('unapplied', () => {
  it('is a decision whose record is still up for review', () => {
    expect(unapplied([{ item_id: 'A' }], items)).toEqual(new Set(['A']));
  });

  it('is not one a run has applied, which took its record off the list', () => {
    expect(unapplied([{ item_id: 'C' }], items).size).toBe(0);
  });

  it('is not one a run refused', () => {
    expect(unapplied([{ item_id: 'A', error: 'that NPI is deactivated' }], items).size).toBe(0);
  });
});

describe('needsRun with a decision no run has applied', () => {
  it('offers a run after one that finished, without being told of the save', () => {
    expect(needsRun(job('done'), false, 0, true)).toBe(true);
  });

  it('leaves a run that is going or about to start to apply it', () => {
    expect(needsRun(job('running'), false, 0, true)).toBe(false);
    expect(needsRun(job('queued'), false, LONG_WAIT - 1, true)).toBe(false);
  });
});
