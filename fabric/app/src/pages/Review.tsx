import { useCallback, useEffect, useState } from 'react';

import { compare, differing, validNpi, type Field } from '../lib/compare';
import { STARTED, applyDecisions, unapplied, undoDecision } from '../lib/jobs';
import {
  NEW_PROVIDER,
  decisionFor,
  describeChoice,
  errorText,
  latest,
  matching,
  newestFirst,
  pageOf,
  parseCandidates,
  uploadedIds,
  waiting,
} from '../lib/review';
import type { Api, Decided, NewDecision, ReviewItem } from '../services/api';

type Item = ReviewItem & { refused: string };

interface Answer {
  choice: string;
  note: string;
}

// Records on a page.
const SHOWN = 20;
const UNANSWERED: Answer = { choice: '', note: '' };

/** A candidate's value, with how it compares with the record's. */
function Compared({ field, record, value }: { field: Field; record: string; value?: string }) {
  const verdict = compare(field, record, value);
  const parts =
    verdict === 'close' && (field === 'npi' || field === 'phone')
      ? differing(record, value ?? '')
      : [{ text: value || '—', differs: false }];
  return (
    <td>
      {parts.map((p, i) => (p.differs ? <mark key={i}>{p.text}</mark> : p.text))}
      {verdict && <small className={verdict}>{verdict}</small>}
    </td>
  );
}

function Card({
  item,
  answer,
  onChange,
}: {
  item: Item;
  answer: Answer;
  onChange: (next: Answer) => void;
}) {
  const radio = (value: string, label: string, disabled = false) => (
    <input
      type="radio"
      name={item.item_id}
      aria-label={label}
      disabled={disabled}
      checked={answer.choice === value}
      onChange={() => onChange({ ...answer, choice: value })}
    />
  );
  const candidates = parseCandidates(item.candidates);
  const scored = candidates.some((c) => c.score !== undefined);
  const address = [item.address, item.city, item.state].filter(Boolean).join(', ');
  return (
    <fieldset disabled={Boolean(item.refused)}>
      <legend>{item.name}</legend>
      <p className="reason">{item.reason}</p>
      {item.refused && (
        <p className="problem">
          An earlier decision was refused: {item.refused}. Remove it under Decisions
          made, then decide again.
        </p>
      )}
      <div className="scroll">
        <table className="choices">
          <thead>
            <tr>
              <th>Choose</th>
              <th>Name</th>
              <th>NPI</th>
              <th>Address</th>
              <th>Phone</th>
              <th>Specialty</th>
              {scored && <th>Rules score</th>}
            </tr>
          </thead>
          <tbody>
            <tr>
              <th>This record ({item.source_system})</th>
              <td>{item.name}</td>
              <td>
                {item.npi || '—'}
                {item.npi && !validNpi(item.npi) && (
                  <small className="different">fails the NPI check digit</small>
                )}
              </td>
              <td>{address}</td>
              <td>{item.phone || '—'}</td>
              <td>{item.specialty || '—'}</td>
              {scored && <td />}
            </tr>
            {candidates.map((c, index) => (
              <tr key={c.npi}>
                <td>
                  <label className="pick">
                    {index + 1}
                    {radio(c.npi, `Match ${c.name}, NPI ${c.npi}`, c.deactivated)}
                  </label>
                  {c.ai && <small>AI: {c.ai} confidence</small>}
                </td>
                <Compared
                  field="name"
                  record={item.name}
                  value={c.deactivated ? `${c.name} (deactivated)` : c.name}
                />
                <Compared field="npi" record={item.npi} value={c.npi} />
                <Compared field="address" record={address} value={c.address} />
                <Compared field="phone" record={item.phone} value={c.phone} />
                <Compared field="specialty" record={item.specialty} value={c.specialty} />
                {scored && <td>{c.score?.toFixed(2) ?? '—'}</td>}
              </tr>
            ))}
            <tr>
              <td>{radio(NEW_PROVIDER, 'None of these: a new provider')}</td>
              <td colSpan={scored ? 6 : 5}>None of these: a new provider</td>
            </tr>
          </tbody>
        </table>
      </div>
      {scored && (
        <p className="reason">
          The rules score runs from 0 to 1 and is not a probability. A match without review
          needs 0.85 and a lead of 0.03.
        </p>
      )}
      <label>
        Note
        <input
          maxLength={400}
          value={answer.note}
          onChange={(e) => onChange({ ...answer, note: e.target.value })}
        />
      </label>
      {(answer.choice || answer.note) && (
        <button type="button" className="small secondary" onClick={() => onChange(UNANSWERED)}>
          Clear
        </button>
      )}
    </fieldset>
  );
}

// The most recent are the ones worth taking back.
const LISTED = 20;

function Made({
  decisions,
  names,
  pending,
  busy,
  onUndo,
}: {
  decisions: Decided[];
  names: Record<string, string>;
  pending: Set<string>;
  busy: boolean;
  onUndo: (itemId: string) => void;
}) {
  const [asked, setAsked] = useState('');
  if (!decisions.length) return null;
  return (
    <>
      <h2>Decisions made</h2>
      <p>
        {decisions.length > LISTED
          ? `The newest ${LISTED} of ${decisions.length}.`
          : `${decisions.length} in all.`}{' '}
        Undo deletes a decision and runs again, so the record returns to the list
        above.
      </p>
      <ul>
        {latest(decisions, LISTED).map((d) => (
          <li key={d.item_id}>
            {names[d.item_id] ?? d.item_id} ({d.item_id}):{' '}
            {d.decision === 'new_provider'
              ? 'a new provider'
              : `matched to NPI ${d.chosen_id}`}
            , by {d.reviewer}
            {d.error ? ` — refused: ${d.error}` : ''}
            {pending.has(d.item_id) && <strong> — waiting for a run</strong>}{' '}
            {asked === d.item_id ? (
              <>
                <button
                  type="button"
                  className="small"
                  disabled={busy}
                  onClick={() => {
                    setAsked('');
                    onUndo(d.item_id);
                  }}
                >
                  Confirm undo
                </button>{' '}
                <button type="button" className="small secondary" onClick={() => setAsked('')}>
                  Keep
                </button>
              </>
            ) : (
              <button type="button" className="small secondary" onClick={() => setAsked(d.item_id)}>
                Undo
              </button>
            )}
          </li>
        ))}
      </ul>
    </>
  );
}

export function Review({
  api,
  finished,
  onQueued,
}: {
  api: Api;
  finished: string;
  onQueued: (missed: boolean) => void;
}) {
  const [items, setItems] = useState<Item[]>();
  const [answers, setAnswers] = useState<Record<string, Answer>>({});
  const [problems, setProblems] = useState<string[]>([]);
  const [message, setMessage] = useState('');
  const [busy, setBusy] = useState(false);
  const [confirming, setConfirming] = useState(false);
  const [made, setMade] = useState<Decided[]>([]);
  const [names, setNames] = useState<Record<string, string>>({});
  const [pending, setPending] = useState(new Set<string>());
  const [filter, setFilter] = useState('');
  const [asked, setAsked] = useState(0);

  const load = useCallback(
    () =>
      Promise.all([
        api.reviewItems(),
        api.decisions(),
        // The list still works, in record ID order, if the uploads cannot be read.
        uploadedIds(api).catch((error: unknown) => {
          setProblems([`Newest uploads could not be put first: ${errorText(error)}`]);
          return [];
        }),
      ])
        .then(async ([all, decided, uploaded]) => {
          setItems(newestFirst(waiting(all, decided), uploaded));
          setMade(decided);
          setPending(unapplied(decided, all));
          const ids = latest(decided, LISTED).map((d) => d.item_id);
          const held = ids.length ? await api.sourceRecords(ids) : [];
          setNames(Object.fromEntries(held.map((r) => [r.record_id, r.name])));
        })
        .catch((error: unknown) => setProblems([errorText(error)])),
    [api],
  );

  useEffect(() => {
    void load();
  }, [load, finished]);

  const found = matching(items ?? [], filter);
  const { rows: shown, page, pages, from, to } = pageOf(found, asked, SHOWN);
  // Answers on other pages, or hidden by the filter, are applied too.
  const answered = (items ?? []).filter((item) => answers[item.item_id]?.choice);
  const chosen = answered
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
    setConfirming(false);
    onQueued(result.saved.length > 0 && result.message !== STARTED);
    await load();
    setBusy(false);
  };

  const undo = async (itemId: string) => {
    setBusy(true);
    setProblems([]);
    setMessage('');
    let missed = false;
    try {
      const said = await undoDecision(api, itemId);
      setMessage(`Decision removed. ${said}`);
      missed = said !== STARTED;
    } catch (error) {
      setProblems([errorText(error)]);
      // The decision may be gone with no run started to take it back.
      missed = true;
    }
    onQueued(missed);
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
          {items.length > SHOWN && ' The newest uploads come first.'}
        </p>
      )}
      {items && items.length > 0 && (
        <>
          <label>
            Filter by name, city, state, reason or record ID
            <input
              value={filter}
              onChange={(e) => {
                setFilter(e.target.value);
                setAsked(0);
              }}
            />
          </label>
          <p className="pager">
            <span>
              {found.length ? `${from}–${to} of ${found.length}` : 'No record matches.'}
            </span>
            {pages > 1 && (
              <>
                <button
                  type="button"
                  className="small secondary"
                  disabled={page === 0}
                  onClick={() => setAsked(page - 1)}
                >
                  Previous
                </button>
                <button
                  type="button"
                  className="small secondary"
                  disabled={page === pages - 1}
                  onClick={() => setAsked(page + 1)}
                >
                  Next
                </button>
              </>
            )}
          </p>
        </>
      )}
      {shown.map((item) => (
        <Card
          key={item.item_id}
          item={item}
          answer={answers[item.item_id] ?? UNANSWERED}
          onChange={(next) => {
            setConfirming(false);
            setAnswers((all) => ({ ...all, [item.item_id]: next }));
          }}
        />
      ))}
      {(shown.length > 0 || chosen.length > 0) && !confirming && (
        <button type="button" disabled={busy || !chosen.length} onClick={() => setConfirming(true)}>
          Apply {chosen.length} {chosen.length === 1 ? 'decision' : 'decisions'}
        </button>
      )}
      {confirming && chosen.length > 0 && (
        <div className="confirm">
          <p>Check before applying:</p>
          <ul>
            {answered.map((item) => (
              <li key={item.item_id}>{describeChoice(item, answers[item.item_id].choice)}</li>
            ))}
          </ul>
          <button type="button" disabled={busy} onClick={() => void apply()}>
            {busy ? 'Applying…' : 'Confirm and apply'}
          </button>{' '}
          <button
            type="button"
            className="secondary"
            disabled={busy}
            onClick={() => setConfirming(false)}
          >
            Back
          </button>
        </div>
      )}
      <Made
        decisions={made}
        names={names}
        pending={pending}
        busy={busy}
        onUndo={(itemId) => void undo(itemId)}
      />
    </>
  );
}
