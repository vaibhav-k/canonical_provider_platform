export interface SearchForm {
  name: string;
  npi: string;
  specialty: string;
  city: string;
  state: string;
  zip: string;
}

export const emptySearch: SearchForm = {
  name: '',
  npi: '',
  specialty: '',
  city: '',
  state: '',
  zip: '',
};

export interface Filter {
  name?: { contains: string };
  npi?: { startsWith: string };
  specialty?: { contains: string };
  city?: { contains: string };
  state?: { eq: string };
  zip?: { startsWith: string };
}

/** What a search box holds after typing: the NPI box takes ten digits at most. */
export function typed(field: keyof SearchForm, value: string): string {
  return field === 'npi' ? value.replace(/\D/g, '').slice(0, 10) : value;
}

/** The database filter for the filled-in fields, or undefined for all rows. */
export function buildFilter(form: SearchForm): Filter | undefined {
  const name = form.name.trim();
  const npi = form.npi.trim();
  const specialty = form.specialty.trim();
  const city = form.city.trim();
  const state = form.state.trim().toUpperCase();
  const zip = form.zip.trim();
  const filter: Filter = {
    ...(name && { name: { contains: name } }),
    ...(npi && { npi: { startsWith: npi } }),
    ...(specialty && { specialty: { contains: specialty } }),
    ...(city && { city: { contains: city } }),
    ...(state && { state: { eq: state } }),
    ...(zip && { zip: { startsWith: zip } }),
  };
  return Object.keys(filter).length ? filter : undefined;
}

/** One row per provider, in the order found, with how many more addresses matched. */
export function oneEach<T extends { provider_id: string }>(
  sites: T[],
): { site: T; more: number }[] {
  const rows = new Map<string, { site: T; more: number }>();
  for (const site of sites) {
    const row = rows.get(site.provider_id);
    if (row) row.more += 1;
    else rows.set(site.provider_id, { site, more: 0 });
  }
  return [...rows.values()];
}
