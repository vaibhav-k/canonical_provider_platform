export interface SearchForm {
  name: string;
  specialty: string;
  city: string;
  state: string;
  zip: string;
}

export const emptySearch: SearchForm = {
  name: '',
  specialty: '',
  city: '',
  state: '',
  zip: '',
};

export interface Filter {
  name?: { contains: string };
  specialty?: { contains: string };
  city?: { contains: string };
  state?: { eq: string };
  zip?: { startsWith: string };
}

/** The database filter for the filled-in fields, or undefined for all rows. */
export function buildFilter(form: SearchForm): Filter | undefined {
  const name = form.name.trim();
  const specialty = form.specialty.trim();
  const city = form.city.trim();
  const state = form.state.trim().toUpperCase();
  const zip = form.zip.trim();
  const filter: Filter = {
    ...(name && { name: { contains: name } }),
    ...(specialty && { specialty: { contains: specialty } }),
    ...(city && { city: { contains: city } }),
    ...(state && { state: { eq: state } }),
    ...(zip && { zip: { startsWith: zip } }),
  };
  return Object.keys(filter).length ? filter : undefined;
}
