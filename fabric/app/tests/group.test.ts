import { describe, expect, test } from 'vitest';
import { groupAlike } from '../src/lib/group';

const item = (item_id: string, more: Partial<Record<string, string>> = {}) => ({
  item_id,
  name: 'Sonja Verhelle',
  address: '7400 Merton Minter St',
  city: 'San Antonio',
  state: 'TX',
  phone: '210-596-1357',
  specialty: '',
  refused: '',
  ...more,
});
const ids = (groups: { item_id: string }[][]) => groups.map((g) => g.map((i) => i.item_id));

describe('groupAlike', () => {
  test('puts one person entered twice on one card, in list order', () => {
    const items = [
      item('a', { specialty: 'Specialist' }),
      item('x', { name: 'Ann Lee' }),
      item('b', { address: '7400 MERTON  MINTER ST.', phone: '(210) 596-1357' }),
    ];
    expect(ids(groupAlike(items))).toEqual([['a', 'b'], ['x']]);
  });

  test.each([
    { phone: '210-596-0000' },
    { phone: '' },
    { address: '' },
    { name: 'Sonja Verhelle Jr' },
  ])('keeps records apart when one has %o', (more) => {
    expect(ids(groupAlike([item('a'), item('b', more)]))).toEqual([['a'], ['b']]);
  });

  test('keeps records apart when their specialties conflict', () => {
    const items = [item('a'), item('b', { specialty: 'Nurse' }), item('c', { specialty: 'Dentist' })];
    expect(ids(groupAlike(items))).toEqual([['a'], ['b'], ['c']]);
  });

  test('leaves a refused record on its own card', () => {
    const items = [item('a', { refused: 'no' }), item('b'), item('c')];
    expect(ids(groupAlike(items))).toEqual([['a'], ['b', 'c']]);
  });
});
