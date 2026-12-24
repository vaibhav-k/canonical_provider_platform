import type { Api, Job, NewUpload, NewUploadRow } from '../src/services/api';

export interface FakeApi extends Api {
  jobs: Job[];
  uploads: NewUpload[];
  uploadRows: NewUploadRow[];
  started: number;
  startFails: boolean;
  failRow: number;
}

/** An in-memory stand-in for the app database. */
export function fakeApi(): FakeApi {
  const api: FakeApi = {
    jobs: [],
    uploads: [],
    uploadRows: [],
    started: 0,
    startFails: false,
    failRow: 0,
    search: () => Promise.resolve([]),
    facts: () => Promise.resolve([]),
    reviewItems: () => Promise.resolve([]),
    decisions: () => Promise.resolve([]),
    decide: () => Promise.resolve(),
    createUpload: (upload) => {
      api.uploads.push(upload);
      return Promise.resolve();
    },
    createUploadRow: (row) => {
      if (row.row_no === api.failRow) return Promise.reject(new Error('lost'));
      api.uploadRows.push(row);
      return Promise.resolve();
    },
    uploadTaken: () => Promise.resolve(false),
    rejectedRows: () => Promise.resolve([]),
    latestJob: () => Promise.resolve(api.jobs.at(-1)),
    createRefreshJob: (job_id) => {
      api.jobs.push({ job_id, kind: 'refresh', status: 'queued', message: '' });
      return Promise.resolve();
    },
    startJob: () => {
      if (api.startFails) return Promise.reject(new Error('refused'));
      api.started += 1;
      return Promise.resolve();
    },
  };
  return api;
}
