import { useCallback, useEffect, useState } from 'react';

import { applyDecisions } from '../lib/jobs';
import {
  NEW_PROVIDER,
  decisionFor,
  errorText,
  parseCandidates,
  waiting,
} from '../lib/review';
import type { Api, NewDecision, ReviewItem } from '../services/api';

type Item = ReviewItem & { refused: string };

interface Answer {
  choice: string;
  note: string;
}

// Enough for one sitting; the rest appear as these are decided.
const SHOWN = 20;
const UNANSWERED: Answer = { choice: '', note: '' };

function Card({
  item,
  answer,
  onChange,
}: {
  item: Item;
  answer: Answer;
  onChange: (next: Answer) => void;
}) {
  const option = (value: string, label: string, disabled = false) => (
    <label key={value} className="option">
      <input
        type="radio"
        name={item.item_id}
        disabled={disabled}
        checked={answer.choice === value}
        onChange={() => onChange({ ...answer, choice: value })}
      />
      {label}
    </label>
  );
  return (
    <fieldset disabled={Boolean(item.refused)}>
      <legend>{item.name}</legend>
      <p>
        {item.address}, {item.city}, {item.state} · {item.phone} · {item.specialty} ·
        from {item.source_system}
      </p>
      <p className="reason">{item.reason}</p>
      {item.refused && (
        <p className="problem">
          An earlier decision was refused: {item.refused}. An administrator has to
          remove it before this item can be decided again.
        </p>
      )}
      {parseCandidates(item.candidates).map((c) =>
        option(
          c.npi,
          `${c.name} — NPI ${c.npi} — ${c.address}${c.deactivated ? ' (deactivated)' : ''}`,
          c.deactivated,
        ),
      )}
      {option(NEW_PROVIDER, 'None of these: a new provider')}
      <label>
        Note
        <input
          maxLength={400}
          value={answer.note}
          onChange={(e) => onChange({ ...answer, note: e.target.value })}
        />
      </label>
    </fieldset>
  );
}

export function Review({
  api,
  finished,
  onQueued,
}: {
  api: Api;
  finished: string;
  onQueued: () => void;
}) {
  const [items, setItems] = useState<Item[]>();
  const [answers, setAnswers] = useState<Record<string, Answer>>({});
  const [problems, setProblems] = useState<string[]>([]);
  const [message, setMessage] = useState('');
  const [busy, setBusy] = useState(false);

  const load = useCallback(
    () =>
      Promise.all([api.reviewItems(), api.decisions()]).then(
        ([all, decided]) => setItems(waiting(all, decided)),
        (error: unknown) => setProblems([errorText(error)]),
      ),
    [api],
  );

  useEffect(() => {
    void load();
  }, [load, finished]);

  const shown = items?.slice(0, SHOWN) ?? [];
  const chosen = shown
    .map((item) => {
      const answer = answers[item.item_id] ?? UNANSWERED;
      return decisionFor(item, answer.choice, answer.note);
    })
    .filter((d): d is NewDecision => d !== undefined);

  const apply = async () => {
    setBusy(true);
    const result = await applyDecisions(api, chosen);
    setProblems(result.problems);
    setMessage(`${result.saved.length} saved. ${result.message}`);
    setAnswers({});
    onQueued();
    await load();
    setBusy(false);
  };

  return (
    <>
      {problems.map((p) => (
        <p key={p} className="problem">
          {p}
        </p>
      ))}
      {message && <p className="status">{message}</p>}
      {!items && !problems.length && <p>Loading…</p>}
      {items && (
        <p>
          {items.length === 1
            ? '1 record waits for a decision.'
            : `${items.length} records wait for a decision.`}
        </p>
      )}
      {shown.map((item) => (
        <Card
          key={item.item_id}
          item={item}
          answer={answers[item.item_id] ?? UNANSWERED}
          onChange={(next) => setAnswers((all) => ({ ...all, [item.item_id]: next }))}
        />
      ))}
      {shown.length > 0 && (
        <button type="button" disabled={busy || !chosen.length} onClick={() => void apply()}>
          Apply {chosen.length} {chosen.length === 1 ? 'decision' : 'decisions'}
        </button>
      )}
    </>
  );
}
