import { plainRunMessage } from '../lib/errors';
import type { Job } from '../services/api';

const WORDS: Record<string, string> = {
  queued: 'Waiting to start',
  running: 'Running',
  done: 'Finished',
  failed: 'Failed',
};

export function JobStatus({ job, problem }: { job?: Job; problem: string }) {
  if (problem) return <p className="problem">Could not check the last run: {problem}</p>;
  if (!job) return <p className="status">No run yet.</p>;
  return (
    <p className={job.status === 'failed' ? 'problem' : 'status'} role="status">
      Last run: {WORDS[job.status] ?? job.status}
      {job.message && ` — ${plainRunMessage(job.message)}`}
    </p>
  );
}
