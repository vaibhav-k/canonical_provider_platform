import type { Api, NewDecision } from '../services/api';
import type { UploadRecord } from './records';
import { errorText } from './review';

async function start(api: Api): Promise<string> {
  try {
    await api.startJob();
  } catch (error) {
    throw new Error(
      `Saved and queued, but the notebook did not start: ${errorText(error)}`,
    );
  }
  return 'Run started.';
}

/** Ask for a run that takes in everything saved so far; say what happened. */
export async function queueRefresh(api: Api): Promise<string> {
  let job = await api.latestJob();
  if (job?.status !== 'queued' && job?.status !== 'running') {
    try {
      await api.createRefreshJob(crypto.randomUUID());
    } catch (error) {
      // Only one job may be open, so someone else may have queued it first.
      job = await api.latestJob();
      if (job?.status !== 'queued' && job?.status !== 'running') throw error;
    }
  }
  if (job?.status === 'running') {
    return 'A run is in progress. Your change is saved; choose Run now when it finishes.';
  }
  return start(api);
}

export interface Applied {
  saved: string[];
  problems: string[];
  message: string;
}

/** Save the decisions one by one, then ask for a run if any was saved. */
export async function applyDecisions(
  api: Api,
  decisions: NewDecision[],
): Promise<Applied> {
  const saved: string[] = [];
  const problems: string[] = [];
  for (const decision of decisions) {
    try {
      await api.decide(decision);
      saved.push(decision.item_id);
    } catch (error) {
      problems.push(`${decision.item_id}: ${errorText(error)}`);
    }
  }
  let message = '';
  if (saved.length) {
    try {
      message = await queueRefresh(api);
    } catch (error) {
      problems.push(errorText(error));
    }
  }
  return { saved, problems, message };
}

/**
 * Store one upload, a row at a time, and return its id.
 *
 * The job ignores an upload until all its rows are there, so a failure half way
 * leaves nothing that would be processed.
 */
export async function sendUpload(
  api: Api,
  fileName: string,
  rows: UploadRecord[],
  onRow: (sent: number) => void,
): Promise<string> {
  const upload_id = crypto.randomUUID();
  await api.createUpload({
    upload_id,
    file_name: fileName.slice(0, 260),
    row_count: rows.length,
  });
  for (const [index, row] of rows.entries()) {
    try {
      await api.createUploadRow({
        upload_id,
        row_no: index + 1,
        payload: JSON.stringify(row),
      });
    } catch (error) {
      throw new Error(
        `Stopped at row ${index + 1} of ${rows.length}: ${errorText(error)}. ` +
          'Nothing from this file will be processed. Upload it again.',
      );
    }
    onRow(index + 1);
  }
  return upload_id;
}
