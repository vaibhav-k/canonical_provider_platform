import { describe, expect, it } from 'vitest';

import {
  applyDecisions,
  queueRefresh,
  sendUpload,
  undoDecision,
} from '../src/lib/jobs';
import { fakeApi } from './fake';

describe('queueRefresh', () => {
  it('queues a refresh job and starts the notebook', async () => {
    const api = fakeApi();
    const message = await queueRefresh(api);
    expect(api.jobs.map((j) => [j.kind, j.status])).toEqual([['refresh', 'queued']]);
    expect(api.started).toBe(1);
    expect(message).toBe('Run started.');
  });

  it('starts the notebook again for a job still waiting', async () => {
    const api = fakeApi();
    api.jobs.push({ job_id: 'j1', kind: 'refresh', status: 'queued', message: '' });
    await queueRefresh(api);
    expect(api.jobs).toHaveLength(1);
    expect(api.started).toBe(1);
  });

  it('leaves a running job alone', async () => {
    const api = fakeApi();
    api.jobs.push({ job_id: 'j1', kind: 'refresh', status: 'running', message: '' });
    expect(await queueRefresh(api)).toBe(
      'A run is in progress. Your change is saved; choose Run now when it finishes.',
    );
    expect(api.started).toBe(0);
  });

  it('uses the job another user queued a moment earlier', async () => {
    const api = fakeApi();
    api.createRefreshJob = () => {
      api.jobs.push({ job_id: 'theirs', kind: 'refresh', status: 'queued', message: '' });
      return Promise.reject(new Error('Cannot insert duplicate key row'));
    };
    expect(await queueRefresh(api)).toBe('Run started.');
    expect(api.started).toBe(1);
  });

  it('passes on any other failure to queue', async () => {
    const api = fakeApi();
    api.createRefreshJob = () => Promise.reject(new Error('denied'));
    await expect(queueRefresh(api)).rejects.toThrow('denied');
  });

  it('says so when the notebook cannot be started', async () => {
    const api = fakeApi();
    api.startFails = true;
    await expect(queueRefresh(api)).rejects.toThrow(
      'Saved and queued, but the notebook did not start: refused',
    );
  });
});

describe('sendUpload', () => {
  const rows = [{ record_id: 'a' }, { record_id: 'b' }];

  it('stores the upload and each row, numbered from 1', async () => {
    const api = fakeApi();
    const seen: number[] = [];
    const id = await sendUpload(api, 'f.csv', rows, (n) => seen.push(n));
    expect(api.uploads).toEqual([{ upload_id: id, file_name: 'f.csv', row_count: 2 }]);
    expect(api.uploadRows.map((r) => [r.upload_id, r.row_no, r.payload])).toEqual([
      [id, 1, '{"record_id":"a"}'],
      [id, 2, '{"record_id":"b"}'],
    ]);
    expect(seen).toEqual([1, 2]);
  });

  it('stops at the first failed row and queues nothing', async () => {
    const api = fakeApi();
    api.failRow = 2;
    await expect(sendUpload(api, 'f.csv', rows, () => {})).rejects.toThrow('row 2 of 2');
    expect(api.jobs).toHaveLength(0);
  });
});

describe('applyDecisions', () => {
  const decision = (item_id: string) => ({
    item_id,
    decision: 'new_provider' as const,
    chosen_id: '',
    note: '',
  });

  it('saves each decision and queues one run', async () => {
    const api = fakeApi();
    const result = await applyDecisions(api, [decision('a'), decision('b')]);
    expect(result).toEqual({ saved: ['a', 'b'], problems: [], message: 'Run started.' });
    expect(api.jobs).toHaveLength(1);
  });

  it('reports the ones that failed and still runs the rest', async () => {
    const api = fakeApi();
    api.decide = (d) =>
      d.item_id === 'a'
        ? Promise.reject(new Error('duplicate key'))
        : Promise.resolve();
    const result = await applyDecisions(api, [decision('a'), decision('b')]);
    expect(result.saved).toEqual(['b']);
    expect(result.problems).toEqual(['a: Someone already decided this item.']);
    expect(api.started).toBe(1);
  });

  it('queues nothing when nothing was saved', async () => {
    const api = fakeApi();
    api.decide = () => Promise.reject(new Error('denied'));
    const result = await applyDecisions(api, [decision('a')]);
    expect(result).toEqual({ saved: [], problems: ['a: denied'], message: '' });
    expect(api.jobs).toHaveLength(0);
  });
});

describe('undoDecision', () => {
  it('removes the decision and asks for a run', async () => {
    const api = fakeApi();
    api.removed = [];
    expect(await undoDecision(api, 'R1')).toBe('Run started.');
    expect(api.removed).toEqual(['R1']);
    expect(api.jobs).toHaveLength(1);
    expect(api.started).toBe(1);
  });

  it('asks for no run when the decision could not be removed', async () => {
    const api = fakeApi();
    api.removeDecision = () => Promise.reject(new Error('denied'));
    await expect(undoDecision(api, 'R1')).rejects.toThrow('denied');
    expect(api.jobs).toHaveLength(0);
  });
});
