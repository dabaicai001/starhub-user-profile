/** Fold case, whitespace and punctuation so near-duplicate text compares equal. */
export function normalizeTrait(text: string): string {
  return text.normalize('NFKC').toLowerCase().replace(/[\s\p{P}]+/gu, '')
}
