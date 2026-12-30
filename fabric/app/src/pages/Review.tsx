import { Fragment, useCallback, useEffect, useState } from 'react';

import { compare, differing, sharesName, summarise, validNpi, type Field } from '../lib/compare';
import { groupAlike } from '../lib/group';
import { STARTED, applyDecisions, unapplied, undoDecision } from '../lib/jobs';
import {
  NEW_PROVIDER,
  decisionFor,
  describeChoice,
  errorText,
  latest,
  matching,
  newestFirst,
  parseCandidates,
  type Candidate,
  uploadedIds,
  waiting,
} from '../lib/review';
import type { Api, Decided, NewDecision, ReviewItem } from '../services/api';

type Item = ReviewItem & { refused: string };

interface Answer {
  choice: string;
  note: string;
}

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

/** Every candidate of the records once, with each record's score in record order. */
function shared(items: Item[]) {
  const lists = items.map((i) => parseCandidates(i.candidates));
  const found = new Map<string, Candidate>();
  for (const c of lists.flat()) {
    const known = found.get(c.npi);
    found.set(c.npi, known ? { ...known, ai: known.ai ?? c.ai } : c);
  }
  const all = [...found.values()].map((c) => ({
    ...c,
    other: !items.some((i) => sharesName(i.name, c.name)),
    scores: lists
      .map((list) => list.find((other) => other.npi === c.npi)?.score?.toFixed(2) ?? '—')
      .join(' / '),
  }));
  // Those sharing a name come first; each group keeps its order by score.
  return all.sort((a, b) => Number(a.other) - Number(b.other));
}

const sources = (items: Item[]) => items.map((i) => i.source_system).join(', ');

/** One card: a record, or several that look like one person. */
export function Card({
  items,
  answer,
  onChange,
}: {
  items: Item[];
  answer: Answer;
  onChange: (next: Answer) => void;
}) {
  const [item] = items;
  const several = items.length > 1;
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
  const candidates = shared(items);
  const scored = candidates.some((c) => c.score !== undefined);
  const place = (i: Item) => [i.address, i.city, i.state].filter(Boolean).join(', ');
  const address = place(item);
  const specialty = items.find((i) => i.specialty)?.specialty ?? '';
  // Options are numbered from 1: the candidates, then "a new provider".
  const option =
    answer.choice === NEW_PROVIDER
      ? candidates.length + 1
      : candidates.findIndex((c) => c.npi === answer.choice) + 1;
  const state = item.refused ? 'Refused' : option ? `Option ${option} chosen` : 'Not decided';
  return (
    <details className="card">
      <summary>
        <strong>{item.name}</strong>
        <span>
          {[sources(items), [item.city, item.state].filter(Boolean).join(', ')]
            .filter(Boolean)
            .join(' · ')}
        </span>
        <span className={item.refused ? 'problem' : option ? 'picked' : 'status'}>{state}</span>
      </summary>
      <fieldset disabled={Boolean(item.refused)}>
        <legend className="hidden">{item.name}</legend>
        {several && (
          <p>
            These {items.length} records share a name, address and phone, so one decision
            covers them and they get one provider ID.
          </p>
        )}
        {items.map((i) => (
          <p key={i.item_id} className="reason">
            {several && `${i.source_system}: `}
            {i.reason}
          </p>
        ))}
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
              {items.map((i) => (
                <tr key={i.item_id}>
                  <th>This record ({i.source_system})</th>
                  <td>{i.name}</td>
                  <td>
                    {i.npi || '—'}
                    {i.npi && !validNpi(i.npi) && (
                      <small className="different">fails the NPI check digit</small>
                    )}
                  </td>
                  <td>{place(i)}</td>
                  <td>{i.phone || '—'}</td>
                  <td>{i.specialty || '—'}</td>
                  {scored && <td />}
                </tr>
              ))}
              {candidates.map((c, index) => (
                <Fragment key={c.npi}>
                <tr className={c.other ? 'other' : undefined}>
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
                  <Compared field="specialty" record={specialty} value={c.specialty} />
                  {scored && <td>{c.scores}</td>}
                </tr>
                <tr className={c.other ? 'why other' : 'why'}>
                  <td />
                  <td colSpan={scored ? 6 : 5}>
                    {c.other && <strong>Different name. </strong>}
                    {several && `Against ${item.source_system}. `}
                    {summarise({ name: item.name, npi: item.npi, address, phone: item.phone, specialty }, c)}
                  </td>
                </tr>
                </Fragment>
              ))}
              <tr>
                <td>
                  <label className="pick">
                    {candidates.length + 1}
                    {radio(NEW_PROVIDER, 'None of these: a new provider')}
                  </label>
                </td>
                <td colSpan={scored ? 6 : 5}>None of these: a new provider</td>
              </tr>
            </tbody>
          </table>
        </div>
        {scored && (
          <p className="reason">
            The rules score runs from 0 to 1 and is not a probability. A match without review
            needs 0.85 and a lead of 0.03.{several && ' Scores are listed in record order.'}
            {candidates.some((c) => c.other) && ' A different name is listed last, even with a higher score.'}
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
    </details>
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

  const cards = groupAlike(items ?? []);
  // A card is shown when any of its records matches the filter.
  const found = new Set(matching(items ?? [], filter));
  const shown = cards.filter((card) => card.some((item) => found.has(item)));
  // A card's answer is kept under its first record. Hidden answers are applied too.
  const answered = cards.filter(([first]) => answers[first.item_id]?.choice);
  const chosen = answered
    .flatMap((card) => {
      const answer = answers[card[0].item_id] ?? UNANSWERED;
      return card.map((item) => decisionFor(item, answer.choice, answer.note));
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
          {items.length > 1 && ' The newest uploads come first. Click a record to open it.'}
        </p>
      )}
      {items && items.length > 0 && (
        <label>
          Filter by name, city, state, reason or record ID
          <input value={filter} onChange={(e) => setFilter(e.target.value)} />
        </label>
      )}
      {items && items.length > 0 && !shown.length && <p>No record matches.</p>}
      {(shown.length > 0 || answered.length > 0) && (
        // Stays in view while the list scrolls.
        <div className="actions">
          {!confirming && (
            <button type="button" disabled={busy || !answered.length} onClick={() => setConfirming(true)}>
              Apply {answered.length} {answered.length === 1 ? 'decision' : 'decisions'}
            </button>
          )}
          {confirming && answered.length > 0 && (
            <div className="confirm">
              <p>Check before applying:</p>
              <ul>
                {answered.map((card) => {
                  const [item] = card;
                  const { choice } = answers[item.item_id];
                  // The candidate may come from any record on the card.
                  const candidates = JSON.stringify(shared(card));
                  return (
                    <li key={item.item_id}>
                      {describeChoice({ name: item.name, candidates }, choice)}
                      {card.length > 1 && ` (${card.length} records: ${sources(card)})`}
                    </li>
                  );
                })}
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
        </div>
      )}
      {shown.map((card) => {
        const id = card[0].item_id;
        return (
          <Card
            key={id}
            items={card}
            answer={answers[id] ?? UNANSWERED}
            onChange={(next) => {
              setConfirming(false);
              setAnswers((all) => ({ ...all, [id]: next }));
            }}
          />
        );
      })}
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
