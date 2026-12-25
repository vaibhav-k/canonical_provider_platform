import { useCallback, useEffect, useState } from 'react';

import optimusLogo from './assets/optimus.png';
import perspectaLogo from './assets/perspecta.png';

import { JobStatus } from './components/JobStatus';
import { STARTED, needsRun, queueRefresh, unapplied } from './lib/jobs';
import { errorText } from './lib/review';
import { useJob } from './lib/useJob';
import { Review } from './pages/Review';
import { Search } from './pages/Search';
import { Upload } from './pages/Upload';
import type { Api, Job } from './services/api';
import type { Session } from './services/rayfin';

const TABS = ['Search', 'Review', 'Upload'] as const;
type Tab = (typeof TABS)[number];

/** Milliseconds the job has been seen waiting to start. */
function useWaited(job: Job | undefined): number {
  const [waited, setWaited] = useState(0);
  const id = job?.status === 'queued' ? job.job_id : '';
  useEffect(() => {
    setWaited(0);
    if (!id) return;
    const since = Date.now();
    const timer = setInterval(() => setWaited(Date.now() - since), 10_000);
    return () => clearInterval(timer);
  }, [id]);
  return waited;
}

/**
 * Whether a saved decision is still not applied after the last finished run. Read from
 * the database, so it holds after the page is reloaded.
 */
function useUnapplied(api: Api, finished: string): boolean {
  const [found, setFound] = useState({ after: '', any: false });
  useEffect(() => {
    if (!finished) return;
    let stale = false;
    Promise.all([api.decisions(), api.reviewItems()]).then(
      ([decided, items]) => {
        if (!stale) setFound({ after: finished, any: unapplied(decided, items).size > 0 });
      },
      // The Review screen reports what cannot be read.
      () => undefined,
    );
    return () => {
      stale = true;
    };
  }, [api, finished]);
  // An answer about an earlier run says nothing about this one.
  return found.after === finished && found.any;
}

function Screens({ api }: { api: Api }) {
  const [tab, setTab] = useState<Tab>('Search');
  const { job, problem, refresh } = useJob(api);
  const [runProblem, setRunProblem] = useState('');
  // A change was saved that no run was started for.
  const [leftOver, setLeftOver] = useState(false);
  const waited = useWaited(job);
  // A finished run replaces the tables, so the review queue loads again.
  const finished = job?.status === 'done' ? job.job_id : '';
  const pending = useUnapplied(api, finished);

  // Takes in anything saved while an earlier run was busy, or retries a failed start.
  const runNow = () => {
    setRunProblem('');
    queueRefresh(api).then(
      (message) => {
        setLeftOver(message !== STARTED);
        refresh();
      },
      (error: unknown) => {
        setRunProblem(errorText(error));
        refresh();
      },
    );
  };
  const queued = useCallback(
    (missed: boolean) => {
      setLeftOver(missed);
      refresh();
    },
    [refresh],
  );
  return (
    <>
      <nav>
        {TABS.map((name) => (
          <button
            key={name}
            type="button"
            aria-current={name === tab ? 'page' : undefined}
            onClick={() => setTab(name)}
          >
            {name}
          </button>
        ))}
      </nav>
      <div className="runbar">
        <JobStatus job={job} problem={problem} />
        {needsRun(job, leftOver, waited, pending) && (
          <button type="button" className="secondary" onClick={runNow}>
            Run now
          </button>
        )}
      </div>
      {runProblem && <p className="problem">{runProblem}</p>}
      <main>
        {tab === 'Search' && <Search api={api} />}
        {tab === 'Review' && <Review api={api} finished={finished} onQueued={queued} />}
        {tab === 'Upload' && <Upload api={api} job={job} onQueued={queued} />}
      </main>
    </>
  );
}

export function App({ session }: { session: Session }) {
  const [state, setState] = useState<'checking' | 'out' | 'in'>('checking');
  const [problem, setProblem] = useState('');

  useEffect(() => {
    session.resume().then(
      (signedIn) => setState(signedIn ? 'in' : 'out'),
      (error: unknown) => {
        setProblem(errorText(error));
        setState('out');
      },
    );
  }, [session]);

  const signIn = () => {
    setProblem('');
    session.signIn().then(
      (signedIn) => setState(signedIn ? 'in' : 'out'),
      (error: unknown) => setProblem(errorText(error)),
    );
  };

  return (
    <>
      <header>
        <h1>Provider data</h1>
        <span className="tag">Synthetic data</span>
        <span className="logos">
          <img src={perspectaLogo} alt="Perspecta" />
          <img src={optimusLogo} alt="Optimus Information" />
        </span>
      </header>
      {state === 'in' && <Screens api={session.api} />}
      {state === 'checking' && <p>Signing in…</p>}
      {state === 'out' && (
        <main>
          <button type="button" onClick={signIn}>
            Sign in with Fabric
          </button>
        </main>
      )}
      {problem && <p className="problem">{problem}</p>}
    </>
  );
}
