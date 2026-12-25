import { Fragment, useEffect, useState, type ChangeEvent } from 'react';

import { STARTED, queueRefresh, sendUpload } from '../lib/jobs';
import { RECORD_COLUMNS, parseRecords, template, type Parsed } from '../lib/records';
import { changes, findReplaced, type Replaced, type Shown } from '../lib/replaced';
import { errorText } from '../lib/review';
import type { Api, Job, UploadRow } from '../services/api';

const PREVIEW = 20;
const NONE: NonNullable<Parsed['rows']> = [];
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

/** One side of a replacement, on one line, with what changes marked. */
function Line({ parts }: { parts: Shown[] }) {
  return parts.map((p, i) => (
    <Fragment key={i}>
      {i > 0 && ' · '}
      {p.label && `${p.label} `}
      {p.differs ? <mark>{p.text}</mark> : p.text}
    </Fragment>
  ));
}

/** Each record the file would replace, as held now and as the file has it. */
function Replacing({ replaced }: { replaced: Replaced[] }) {
  return (
    <>
      <p className="problem">
        {replaced.length === 1
          ? '1 row reuses a record ID and will replace that record.'
          : `${replaced.length} rows reuse a record ID and will replace those records.`}
      </p>
      <div className="scroll">
        <table className="choices">
          <thead>
            <tr>
              <th>Record ID</th>
              <th>Now</th>
              <th>Will become</th>
            </tr>
          </thead>
          <tbody>
            {replaced.slice(0, PREVIEW).map(({ record_id, now, waiting, next }) => {
              const sides = changes(now, next);
              return (
                <tr key={record_id}>
                  <td>{record_id}</td>
                  <td>
                    <Line parts={sides.now} />
                    {waiting ? ' (uploaded, not yet run)' : ''}
                  </td>
                  <td>
                    <Line parts={sides.next} />
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      {replaced.length > PREVIEW && <p>Shown: {PREVIEW} of {replaced.length}.</p>}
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
  onQueued: (missed: boolean) => void;
}) {
  const [name, setName] = useState('');
  const [parsed, setParsed] = useState<Parsed>();
  const [sent, setSent] = useState(0);
  const [busy, setBusy] = useState(false);
  const [uploadId, setUploadId] = useState('');
  const [message, setMessage] = useState('');
  const [problem, setProblem] = useState('');
  // Undefined until the file has been checked against the records held.
  const [replaced, setReplaced] = useState<Replaced[]>();
  const [agreed, setAgreed] = useState(false);

  useEffect(() => {
    setReplaced(undefined);
    setAgreed(false);
    if (!parsed?.rows?.length) return;
    // A later file must not be overwritten by the answer for an earlier one.
    let current = true;
    findReplaced(api, parsed.rows).then(
      (found) => {
        if (current) setReplaced(found);
      },
      (error: unknown) => {
        if (current) setProblem(`The file could not be checked: ${errorText(error)}`);
      },
    );
    return () => {
      current = false;
    };
  }, [api, parsed]);

  const choose = async (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    setProblem('');
    setMessage('');
    setUploadId('');
    setSent(0);
    setName(file?.name ?? '');
    setParsed(file ? parseRecords(await file.text()) : undefined);
  };

  const rows = parsed?.rows ?? NONE;
  const ready = replaced !== undefined && (!replaced.length || agreed);

  const send = async () => {
    setBusy(true);
    setProblem('');
    // True once rows are saved and until a run has been started for them.
    let missed = false;
    try {
      setUploadId(await sendUpload(api, name, rows, setSent));
      missed = true;
      const said = await queueRefresh(api);
      setMessage(said);
      missed = said !== STARTED;
    } catch (error) {
      setProblem(errorText(error));
    }
    setParsed(undefined);
    onQueued(missed);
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
          {!replaced && !problem && <p>Checking for records already held…</p>}
          {replaced && replaced.length > 0 && (
            <>
              <Replacing replaced={replaced} />
              <label className="option">
                <input
                  type="checkbox"
                  checked={agreed}
                  disabled={busy}
                  onChange={(e) => setAgreed(e.target.checked)}
                />
                Replace these records
              </label>
            </>
          )}
          <button type="button" disabled={busy || !ready} onClick={() => void send()}>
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
