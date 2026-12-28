import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, test } from 'vitest';

import { Card } from '../src/pages/Review';

const candidate = (npi: string) => ({
  npi,
  name: 'Peggy Ballet',
  address: '1 Main St',
  deactivated: false,
});

function card(choice: string, refused = '') {
  const item = {
    item_id: 'r1',
    npi: '',
    name: 'Sonja Verhelle',
    address: '1 Main St',
    city: 'San Antonio',
    state: 'TX',
    phone: '',
    specialty: '',
    source_system: 'SRC020',
    reason: 'names differ',
    candidates: JSON.stringify([candidate('1111111111'), candidate('2222222222')]),
    refused,
  };
  return renderToStaticMarkup(
    createElement(Card, { items: [item], answer: { choice, note: '' }, onChange: () => {} }),
  );
}

const summary = (html: string) => /<summary>(.*?)<\/summary>/.exec(html)?.[1] ?? '';

describe('a review card', () => {
  test('starts collapsed, saying who the record is', () => {
    const html = card('');
    expect(html.startsWith('<details class="card">')).toBe(true);
    for (const text of ['Sonja Verhelle', 'SRC020', 'San Antonio, TX', 'Not decided']) {
      expect(summary(html)).toContain(text);
    }
  });

  test('shows the chosen option while collapsed', () => {
    expect(summary(card('2222222222'))).toContain('Option 2 chosen');
    expect(summary(card('new'))).toContain('Option 3 chosen');
  });

  test('flags a refused decision while collapsed', () => {
    expect(summary(card('', 'bad NPI'))).toContain('Refused');
  });

  test('numbers the new-provider option after the candidates', () => {
    const picks = [...card('').matchAll(/<label class="pick">(\d+)</g)].map((m) => m[1]);
    expect(picks).toEqual(['1', '2', '3']);
  });
});

describe('a card for one person entered twice', () => {
  const record = (item_id: string, source_system: string, npi: string, score: number) => ({
    item_id,
    npi,
    name: 'Sonja Verhelle',
    address: '1 Main St',
    city: 'San Antonio',
    state: 'TX',
    phone: '210-596-1357',
    specialty: '',
    source_system,
    reason: `reason of ${source_system}`,
    candidates: JSON.stringify([{ ...candidate('1111111111'), score }]),
    refused: '',
  });
  const html = renderToStaticMarkup(
    createElement(Card, {
      items: [record('a', 'SRC020', '1437353602', 0.66), record('b', 'SRC025', '1487373602', 0.73)],
      answer: { choice: 'new', note: '' },
      onChange: () => {},
    }),
  );

  test('shows both records, their reasons and their scores', () => {
    expect(summary(html)).toContain('SRC020, SRC025');
    for (const text of ['This record (SRC020)', 'This record (SRC025)', '1437353602', '1487373602',
      'reason of SRC020', 'reason of SRC025', '0.66 / 0.73']) {
      expect(html).toContain(text);
    }
  });

  test('offers the shared candidate once, then a new provider', () => {
    expect(html.match(/type="radio"/g)).toHaveLength(2);
    expect(summary(html)).toContain('Option 2 chosen');
  });
});
