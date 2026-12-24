import { useCallback, useEffect, useState } from 'react';

import type { Api, Job } from '../services/api';
import { errorText } from './review';

const EVERY = 10_000;

/** The newest job, asked for again every ten seconds. */
export function useJob(api: Api) {
  const [job, setJob] = useState<Job>();
  const [problem, setProblem] = useState('');
  const refresh = useCallback(() => {
    api.latestJob().then(
      (latest) => {
        setJob(latest);
        setProblem('');
      },
      (error: unknown) => setProblem(errorText(error)),
    );
  }, [api]);

  useEffect(() => {
    refresh();
    const timer = setInterval(refresh, EVERY);
    return () => clearInterval(timer);
  }, [refresh]);

  return { job, problem, refresh };
}
