import { describe, expect, it } from 'vitest';

import { LONG_WAIT, needsRun } from '../src/lib/jobs';

const job = (status: string) => ({ job_id: 'j1', kind: 'refresh', status, message: '' });

describe('needsRun', () => {
  it('offers nothing before any run', () => {
    expect(needsRun(undefined, true, LONG_WAIT)).toBe(false);
  });

  it('offers nothing after a run that finished', () => {
    expect(needsRun(job('done'), false, 0)).toBe(false);
  });

  it('offers nothing while a run is going, even with a change left over', () => {
    expect(needsRun(job('running'), true, LONG_WAIT)).toBe(false);
  });

  it('offers a run after a failed one', () => {
    expect(needsRun(job('failed'), false, 0)).toBe(true);
  });

  it('offers a run for a change that no run was started for', () => {
    expect(needsRun(job('done'), true, 0)).toBe(true);
    expect(needsRun(job('queued'), true, 0)).toBe(true);
  });

  it('gives a queued run five minutes to start', () => {
    expect(needsRun(job('queued'), false, LONG_WAIT - 1)).toBe(false);
    expect(needsRun(job('queued'), false, LONG_WAIT)).toBe(true);
    expect(LONG_WAIT).toBe(300_000);
  });
});
