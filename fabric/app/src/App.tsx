import { useEffect, useState } from 'react';

import { JobStatus } from './components/JobStatus';
import { queueRefresh } from './lib/jobs';
import { errorText } from './lib/review';
import { useJob } from './lib/useJob';
import { Review } from './pages/Review';
import { Search } from './pages/Search';
import { Upload } from './pages/Upload';
import type { Api } from './services/api';
import type { Session } from './services/rayfin';

const TABS = ['Search', 'Review', 'Upload'] as const;
type Tab = (typeof TABS)[number];

function Screens({ api }: { api: Api }) {
  const [tab, setTab] = useState<Tab>('Search');
  const { job, problem, refresh } = useJob(api);
  const [runProblem, setRunProblem] = useState('');
  // A finished run replaces the tables, so the review queue loads again.
  const finished = job?.status === 'done' ? job.job_id : '';

  // Takes in anything saved while an earlier run was busy, or retries a failed start.
  const runNow = () => {
    setRunProblem('');
    queueRefresh(api).then(refresh, (error: unknown) => {
      setRunProblem(errorText(error));
      refresh();
    });
  };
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
      <JobStatus job={job} problem={problem} />
      {job && job.status !== 'running' && (
        <button type="button" onClick={runNow}>
          Run now
        </button>
      )}
      {runProblem && <p className="problem">{runProblem}</p>}
      <main>
        {tab === 'Search' && <Search api={api} />}
        {tab === 'Review' && <Review api={api} finished={finished} onQueued={refresh} />}
        {tab === 'Upload' && <Upload api={api} job={job} onQueued={refresh} />}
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
