import { useEffect, useState, type ChangeEvent } from 'react';

import { queueRefresh, sendUpload } from '../lib/jobs';
import { RECORD_COLUMNS, parseRecords, template, type Parsed } from '../lib/records';
import { errorText } from '../lib/review';
import type { Api, Job, UploadRow } from '../services/api';

const PREVIEW = 20;
const templateUrl = `data:text/csv;charset=utf-8,${encodeURIComponent(template)}`;

/** What became of the last upload, once a run has taken it. */
function Outcome({ api, uploadId, job }: { api: Api; uploadId: string; job?: Job }) {
  const [rejected, setRejected] = useState<UploadRow[]>();
  const [problem, setProblem] = useState('');

  useEffect(() => {
    api
      .uploadTaken(uploadId)
      .then(async (taken) => {
        if (taken) setRejected(await api.rejectedRows(uploadId));
      })
      .catch((error: unknown) => setProblem(errorText(error)));
  }, [api, uploadId, job?.job_id, job?.status]);

  if (problem) return <p className="problem">{problem}</p>;
  if (!rejected) return <p>Waiting for a run to take in the file.</p>;
  if (!rejected.length) return <p className="status">Every row was accepted.</p>;
  return (
    <>
      <p className="problem">Rejected rows: {rejected.length}</p>
      <ul>
        {rejected.map((r) => (
          <li key={r.row_no}>
            Row {r.row_no}: {r.error}
          </li>
        ))}
      </ul>
    </>
  );
}

export function Upload({
  api,
  job,
  onQueued,
}: {
  api: Api;
  job?: Job;
  onQueued: () => void;
}) {
  const [name, setName] = useState('');
  const [parsed, setParsed] = useState<Parsed>();
  const [sent, setSent] = useState(0);
  const [busy, setBusy] = useState(false);
  const [uploadId, setUploadId] = useState('');
  const [message, setMessage] = useState('');
  const [problem, setProblem] = useState('');

  const choose = async (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    setProblem('');
    setMessage('');
    setUploadId('');
    setSent(0);
    setName(file?.name ?? '');
    setParsed(file ? parseRecords(await file.text()) : undefined);
  };

  const rows = parsed?.rows ?? [];

  const send = async () => {
    setBusy(true);
    setProblem('');
    try {
      setUploadId(await sendUpload(api, name, rows, setSent));
      setMessage(await queueRefresh(api));
    } catch (error) {
      setProblem(errorText(error));
    }
    setParsed(undefined);
    onQueued();
    setBusy(false);
  };

  return (
    <>
      <p>
        A CSV file of up to 1,000 provider records.{' '}
        <a href={templateUrl} download="provider_template.csv">
          Download the template
        </a>
      </p>
      <label>
        File
        <input type="file" accept=".csv,text/csv" disabled={busy} onChange={(e) => void choose(e)} />
      </label>
      {parsed?.error && <p className="problem">{parsed.error}</p>}
      {rows.length > 0 && (
        <>
          <p>
            Rows: {rows.length}. Shown: {Math.min(PREVIEW, rows.length)}.
          </p>
          <div className="scroll">
            <table>
              <thead>
                <tr>
                  {RECORD_COLUMNS.map((c) => (
                    <th key={c}>{c}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {rows.slice(0, PREVIEW).map((row, i) => (
                  <tr key={i}>
                    {RECORD_COLUMNS.map((c) => (
                      <td key={c}>{row[c]}</td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <button type="button" disabled={busy} onClick={() => void send()}>
            {busy ? `Sending row ${sent} of ${rows.length}…` : 'Upload and run'}
          </button>
        </>
      )}
      {problem && <p className="problem">{problem}</p>}
      {message && <p className="status">{message}</p>}
      {uploadId && <Outcome api={api} uploadId={uploadId} job={job} />}
    </>
  );
}
