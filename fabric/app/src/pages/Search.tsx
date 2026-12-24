import { useEffect, useState, type FormEvent } from 'react';

import { errorText } from '../lib/review';
import { buildFilter, emptySearch, type SearchForm } from '../lib/search';
import type { Api, Fact, Site } from '../services/api';

const FIELDS: [keyof SearchForm, string][] = [
  ['name', 'Name'],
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
                <th>Site</th>
                <th>Source</th>
                <th>Date</th>
                <th>Confidence</th>
                <th>Band</th>
              </tr>
            </thead>
            <tbody>
              {facts.map((f) => (
                <tr key={f.fact_no}>
                  <td>{f.field}</td>
                  <td>{f.value}</td>
                  <td>{f.site}</td>
                  <td>{f.source_system}</td>
                  <td>{f.source_date}</td>
                  <td>{f.confidence}</td>
                  <td>{f.band}</td>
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
              onChange={(e) => setForm({ ...form, [key]: e.target.value })}
            />
          </label>
        ))}
        <button type="submit">Search</button>
      </form>
      {problem && <p className="problem">{problem}</p>}
      {sites && (
        <>
          <p>
            {sites.length === 50 ? 'First 50 matches.' : `Matches: ${sites.length}`}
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
                {sites.map((s) => (
                  <tr key={`${s.provider_id}/${s.location_id}`}>
                    <td>
                      <button type="button" className="link" onClick={() => setChosen(s)}>
                        {s.name}
                      </button>
                    </td>
                    <td>{s.npi}</td>
                    <td>{s.specialty}</td>
                    <td>{`${s.address}, ${s.city}, ${s.state} ${s.zip}`}</td>
                    <td>{s.phone}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
      {chosen && <Detail key={chosen.provider_id} api={api} site={chosen} />}
    </>
  );
}
