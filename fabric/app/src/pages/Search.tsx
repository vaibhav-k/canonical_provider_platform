import { useEffect, useState, type FormEvent } from 'react';

import { errorText } from '../lib/review';
import { buildFilter, emptySearch, oneEach, typed, type SearchForm } from '../lib/search';
import type { Api, Fact, Site } from '../services/api';

// Providers listed at once.
const LISTED = 50;

const FIELDS: [keyof SearchForm, string][] = [
  ['name', 'Name'],
  ['npi', 'NPI'],
  ['specialty', 'Specialty'],
  ['city', 'City'],
  ['state', 'State'],
  ['zip', 'ZIP'],
];

function Detail({ api, site }: { api: Api; site: Site }) {
  const [facts, setFacts] = useState<Fact[]>();
  const [problem, setProblem] = useState('');

  useEffect(() => {
    api.facts(site.provider_id).then(setFacts, (error: unknown) =>
      setProblem(errorText(error)),
    );
  }, [api, site.provider_id]);

  return (
    <section aria-label="Provider detail">
      <h2>{site.name}</h2>
      <p>{site.npi ? `NPI ${site.npi}` : 'No NPI'}</p>
      {problem && <p className="problem">{problem}</p>}
      {!facts && !problem && <p>Loading…</p>}
      {facts && (
        <div className="scroll">
          <table>
            <thead>
              <tr>
                <th>Field</th>
                <th>Value</th>
                <th>Source</th>
                <th>Confidence</th>
              </tr>
            </thead>
            <tbody>
              {facts.map((f) => (
                <tr key={f.fact_no}>
                  <td>{f.field}</td>
                  <td>
                    {f.value}
                    {f.site && <small>{f.site}</small>}
                  </td>
                  <td>
                    {f.source_system}
                    <small>{f.source_date}</small>
                  </td>
                  <td>
                    {f.confidence}
                    <small>{f.band}</small>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}

export function Search({ api }: { api: Api }) {
  const [form, setForm] = useState(emptySearch);
  const [sites, setSites] = useState<Site[]>();
  const [chosen, setChosen] = useState<Site>();
  const [problem, setProblem] = useState('');

  const found = oneEach(sites ?? []);

  const submit = (event: FormEvent) => {
    event.preventDefault();
    setProblem('');
    setChosen(undefined);
    api.search(buildFilter(form)).then(setSites, (error: unknown) =>
      setProblem(errorText(error)),
    );
  };

  return (
    <>
      <form onSubmit={submit}>
        {FIELDS.map(([key, label]) => (
          <label key={key}>
            {label}
            <input
              value={form[key]}
              inputMode={key === 'npi' ? 'numeric' : undefined}
              onChange={(e) => setForm({ ...form, [key]: typed(key, e.target.value) })}
            />
          </label>
        ))}
        <button type="submit">Search</button>
      </form>
      {problem && <p className="problem">{problem}</p>}
      <div className={chosen ? 'results open' : 'results'}>
        {sites && (
          <div>
            <p>
              {found.length > LISTED || sites.length === 500
                ? `First ${Math.min(found.length, LISTED)} providers. Narrow the search for others.`
                : `Providers: ${found.length}`}
            </p>
            <div className="scroll">
              <table>
                <thead>
                  <tr>
                    <th>Name</th>
                    <th>NPI</th>
                    <th>Specialty</th>
                    <th>Address</th>
                    <th>Phone</th>
                  </tr>
                </thead>
                <tbody>
                  {found.slice(0, LISTED).map(({ site: s, more }) => (
                    <tr
                      key={s.provider_id}
                      className={s.provider_id === chosen?.provider_id ? 'chosen' : undefined}
                    >
                      <td>
                        <button type="button" className="link" onClick={() => setChosen(s)}>
                          {s.name}
                        </button>
                      </td>
                      <td>{s.npi}</td>
                      <td>{s.specialty}</td>
                      <td>
                        {`${s.address}, ${s.city}, ${s.state} ${s.zip}`}
                        {more > 0 && <small>+{more} more</small>}
                      </td>
                      <td>{s.phone}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
        {chosen && <Detail key={chosen.provider_id} api={api} site={chosen} />}
      </div>
    </>
  );
}
