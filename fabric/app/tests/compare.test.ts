import { describe, expect, it } from 'vitest';

import { compare, differing, validNpi, sharesName } from '../src/lib/compare';

describe('validNpi', () => {
  it('passes a correct check digit and fails a wrong one', () => {
    expect(validNpi('1659610350')).toBe(true);
    expect(validNpi('1653610350')).toBe(false);
    expect(validNpi('165961035')).toBe(false);
  });
});

describe('compare', () => {
  it('says nothing when either side is empty', () => {
    expect(compare('phone', '', '361-728-1582')).toBeUndefined();
    expect(compare('npi', '1653610350', undefined)).toBeUndefined();
  });

  it('calls one wrong digit or two swapped neighbours close', () => {
    expect(compare('npi', '1653610350', '1659610350')).toBe('close');
    expect(compare('phone', '3617285182', '361-728-1582')).toBe('close');
    expect(compare('phone', '3617281582', '361-728-1582')).toBe('same');
    expect(compare('phone', '3617285182', '404-548-4410')).toBe('different');
  });

  it('treats a missing first name as close, not the same', () => {
    expect(compare('name', 'Lewis', 'Jason Lewis')).toBe('close');
    expect(compare('name', 'Jason Lewis', 'JASON LEWIS')).toBe('same');
    expect(compare('name', 'Jason Lewis', 'Jasen Lewis')).toBe('close');
    expect(compare('name', 'Lewis', 'Alexus Brown')).toBe('different');
  });

  it('ignores the ZIP and punctuation in an address', () => {
    const record = '5262 S Staples St Ste 338, Corpus Christi, TX';
    expect(compare('address', record, `${record}, 78411`)).toBe('same');
    expect(
      compare('address', record, '5262 South Staples Street Ste 338, Corpus Christi, TX, 78411'),
    ).toBe('close');
    expect(compare('address', record, '5901 Long Dr, Houston, TX, 77087')).toBe('different');
  });

  it('calls the same classification with another specialization close', () => {
    expect(compare('specialty', 'Counselor, Mental Health', 'Counselor, Mental Health')).toBe('same');
    expect(compare('specialty', 'Counselor', 'Counselor, Mental Health')).toBe('close');
    expect(compare('specialty', 'Dentist', 'Counselor')).toBe('different');
  });
});

describe('differing', () => {
  it('marks the digits that differ, keeping the punctuation as written', () => {
    const parts = differing('3617285182', '361-728-1582');
    expect(parts.map((p) => p.text).join('')).toBe('361-728-1582');
    expect(parts.filter((p) => p.differs).map((p) => p.text)).toEqual(['15']);
  });

  it('marks nothing when the lengths differ', () => {
    expect(differing('123', '1234')).toEqual([{ text: '1234', differs: false }]);
  });
});

describe('sharesName', () => {
  it.each([
    ['Sonja Verhelle', 'Sonja Verhelle'],
    ['Sonia Verhele', 'Sonja Verhelle'], // typos
    ['Mackey Btuce', 'Bruce Mackey'], // swapped
    ['Sabrina Llarena', 'Sabrina Delgado'], // new surname
    ['A. Rodriguez', 'Ana Rodriguez'],
  ])('%s shares a name with %s', (record, candidate) => {
    expect(sharesName(record, candidate)).toBe(true);
  });

  it.each([
    ['David Moser', 'Danae Stidham'],
    ['John Smith Jr', 'Peter Brown Jr'], // a suffix is not a name
    ['Weaver', 'Charlene Wichert'],
  ])('%s shares no name with %s', (record, candidate) => {
    expect(sharesName(record, candidate)).toBe(false);
  });

  it('does not call a name different when there is too little to go on', () => {
    expect(sharesName('J Li', 'Wei Li')).toBe(true);
    expect(sharesName('', 'Wei Zhang')).toBe(true);
  });
});
