// Records that look like one person are reviewed together. The same rule is in
// `src/npifinder/canonical/decisions.py`, which gives them one provider ID.

interface Entry {
  name: string;
  address: string;
  city: string;
  state: string;
  phone: string;
  specialty: string;
  refused: string;
}

const words = (text: string) =>
  text
    .toLowerCase()
    .replace(/[^\p{L}\p{N}]+/gu, ' ')
    .trim();

/** Name, address and phone, or nothing when one of them is missing. */
function likeness(item: Entry): string {
  const name = words(item.name);
  const address = words(item.address);
  const phone = item.phone.replace(/\D/g, '');
  if (!name || !address || !phone) return '';
  return [name, address, words(item.city), words(item.state), phone].join('|');
}

/**
 * The items as cards, in list order. Records share a card when their name, address and
 * phone agree and their specialties do not conflict. A refused record stays alone.
 */
export function groupAlike<T extends Entry>(items: T[]): T[][] {
  const alike = new Map<string, T[]>();
  for (const item of items) {
    const key = item.refused ? '' : likeness(item);
    if (key) alike.set(key, [...(alike.get(key) ?? []), item]);
  }
  for (const [key, group] of alike) {
    const specialties = new Set(group.map((i) => words(i.specialty)).filter(Boolean));
    if (specialties.size > 1) alike.delete(key);
  }
  const placed = new Set<T>();
  return items.flatMap((item) => {
    if (placed.has(item)) return [];
    const group = (item.refused ? undefined : alike.get(likeness(item))) ?? [item];
    group.forEach((i) => placed.add(i));
    return [group];
  });
}
