import { describe, expect, it } from 'vitest';

import { buildFilter, emptySearch } from '../src/lib/search';

describe('buildFilter', () => {
  it('filters nothing for a blank form', () => {
    expect(buildFilter(emptySearch)).toBeUndefined();
    expect(buildFilter({ ...emptySearch, name: '   ' })).toBeUndefined();
  });

  it('uses only the fields that were filled in', () => {
    expect(buildFilter({ ...emptySearch, state: ' tx ' })).toEqual({
      state: { eq: 'TX' },
    });
  });

  it('matches part of a name, specialty or city, and the start of a ZIP', () => {
    expect(
      buildFilter({ name: 'Lee', specialty: 'cardio', city: 'Austin', npi: '', state: '', zip: '787' }),
    ).toEqual({
      name: { contains: 'Lee' },
      specialty: { contains: 'cardio' },
      city: { contains: 'Austin' },
      zip: { startsWith: '787' },
    });
  });
});
