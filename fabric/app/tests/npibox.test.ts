import { describe, expect, it } from 'vitest';

import { typed } from '../src/lib/search';

describe('typed', () => {
  it('keeps only digits in the NPI box', () => {
    expect(typed('npi', 'Layrisson')).toBe('');
    expect(typed('npi', ' 156-889 2479x')).toBe('1568892479');
  });

  it('stops the NPI at ten digits', () => {
    expect(typed('npi', '156889247900')).toBe('1568892479');
  });

  it('leaves the other boxes as written', () => {
    expect(typed('name', "O'Neil 3rd")).toBe("O'Neil 3rd");
  });
});
