/**
 * Local hybrid retrieval building blocks.
 *
 * The shape follows what the mainstream memory projects converged on: mem0 v3
 * fuses semantic similarity, BM25 keyword match and entity signals into one
 * score; Letta keeps an always-in-context block plus a searchable archive. This
 * module is the "no service, no network" version of that idea:
 *
 * - tokens: CJK runs become character bigrams, Latin/digit runs stay words;
 * - vectors: sparse TF-IDF hashed into 512 buckets, L2-normalised, so cosine is
 *   a plain dot product. This is a real vector index (not a bag-of-words
 *   overlap), it just does not need an embedding model or a vector database;
 * - bm25: keyword scoring for the second signal, normalised to 0..1;
 * - cluster: near-duplicate grouping, used to fold repeated experiences.
 *
 * If the host ever exposes an embedding endpoint, only `vectorize` has to
 * change: every caller already treats the result as an opaque unit vector.
 */

/** Sparse-vector width; enough to keep collisions rare for a few hundred entries. */
const DIMS = 512

/**
 * Tokenize for retrieval without a model or a dictionary: CJK runs become
 * character bigrams (Chinese words are usually two characters), while Latin
 * and digit runs stay whole words.
 * @param text - query or memory text.
 * @returns distinct lowercase tokens.
 */
export function tokens(text: string): string[] {
  const result = new Set<string>()
  for (const match of text.toLowerCase().matchAll(/[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}]+|[\p{L}\p{N}_-]+/gu)) {
    const run = match[0]
    if (/^[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}]+$/u.test(run)) {
      if (run.length === 1) result.add(run)
      for (let index = 0; index < run.length - 1; index += 1) result.add(run.slice(index, index + 2))
    } else if (run.length >= 2) {
      result.add(run)
    }
  }
  return [...result]
}

/** Stable FNV-1a hash of one token into a vector bucket. */
function bucket(token: string): number {
  let hash = 0x811c9dc5
  for (let index = 0; index < token.length; index += 1) {
    hash ^= token.charCodeAt(index)
    hash = Math.imul(hash, 0x01000193) >>> 0
  }
  return hash % DIMS
}

/**
 * Inverse document frequency over a corpus. The query is normally part of the
 * corpus so a token that appears only in the query still gets a usable weight.
 * @param documents - texts that make up the corpus.
 * @returns token → idf weight.
 */
export function buildIdf(documents: readonly string[]): Map<string, number> {
  const df = new Map<string, number>()
  for (const document of documents) {
    for (const token of new Set(tokens(document))) df.set(token, (df.get(token) ?? 0) + 1)
  }
  const total = documents.length
  const idf = new Map<string, number>()
  for (const [token, count] of df) idf.set(token, Math.log(1 + total / (1 + count)) + 1)
  return idf
}

/**
 * Project one text into the sparse TF-IDF vector space.
 * @param text - text to embed.
 * @param idf - corpus weights from {@link buildIdf}.
 * @returns an L2-normalised vector; cosine against another vector is a dot product.
 */
export function vectorize(text: string, idf: Map<string, number>): Float64Array {
  const vector = new Float64Array(DIMS)
  const counts = new Map<string, number>()
  for (const token of tokens(text)) counts.set(token, (counts.get(token) ?? 0) + 1)
  for (const [token, count] of counts) {
    const index = bucket(token)
    vector[index] = (vector[index] ?? 0) + (1 + Math.log(count)) * (idf.get(token) ?? 1)
  }
  let norm = 0
  for (const value of vector) norm += value * value
  norm = Math.sqrt(norm)
  if (norm > 0) {
    for (let index = 0; index < vector.length; index += 1) vector[index] = (vector[index] ?? 0) / norm
  }
  return vector
}

/**
 * Cosine similarity of two unit vectors produced by {@link vectorize}.
 * @param left - first unit vector.
 * @param right - second unit vector.
 * @returns similarity in 0..1.
 */
export function cosine(left: Float64Array, right: Float64Array): number {
  let dot = 0
  for (let index = 0; index < left.length; index += 1) dot += (left[index] ?? 0) * (right[index] ?? 0)
  return dot
}

/**
 * Similarity of two short texts, used to confirm a candidate trait or to merge
 * repeated experiences. Kept separate from the corpus ranker so the threshold is
 * stable no matter how large the store is.
 * @param left - first text.
 * @param right - second text.
 * @returns similarity in 0..1.
 */
export function similarity(left: string, right: string): number {
  const documents = [left, right]
  const idf = buildIdf(documents)
  return cosine(vectorize(left, idf), vectorize(right, idf))
}

/**
 * Okapi BM25 over a small corpus. Scores stay unbounded on purpose: normalising
 * to the best document would let every query pass an absolute threshold, because
 * the top document always scores 1.
 * @param documents - corpus in the same order as the caller's entries.
 * @param query - current user message.
 * @returns one raw score per document.
 */
export function bm25(documents: readonly string[], query: string): number[] {
  const k1 = 1.2
  const b = 0.75
  const queryTokens = tokens(query)
  const tokenised = documents.map(document => tokens(document))
  const average = tokenised.reduce((sum, doc) => sum + doc.length, 0) / Math.max(tokenised.length, 1)
  const df = new Map<string, number>()
  for (const doc of tokenised) {
    for (const token of new Set(doc)) df.set(token, (df.get(token) ?? 0) + 1)
  }
  const total = tokenised.length
  return tokenised.map(doc => {
    const frequency = new Map<string, number>()
    for (const token of doc) frequency.set(token, (frequency.get(token) ?? 0) + 1)
    let score = 0
    for (const token of queryTokens) {
      const count = frequency.get(token)
      if (count === undefined) continue
      const appears = df.get(token) ?? 0
      const idf = Math.log(1 + (total - appears + 0.5) / (appears + 0.5))
      const length = doc.length / Math.max(average, 1)
      score += idf * (count * (k1 + 1)) / (count + k1 * (1 - b + b * length))
    }
    return score
  })
}

/**
 * Squash an unbounded keyword score into 0..1 without making the best document
 * equal to 1 regardless of how weak it is.
 * @param score - raw BM25 score.
 * @returns a value in 0..1.
 */
export function saturate(score: number): number {
  return score <= 0 ? 0 : score / (score + 2)
}

/**
 * Group near-identical texts by cosine similarity. Used to fold repeated
 * experiences instead of stacking one line per occurrence, the way mem0 and
 * Graphiti merge equivalent statements.
 * @param texts - texts to group.
 * @param threshold - minimum cosine for two texts to join the same group.
 * @returns groups of indices, each group in its original order.
 */
export function cluster(texts: readonly string[], threshold: number): number[][] {
  const idf = buildIdf(texts)
  const vectors = texts.map(text => vectorize(text, idf))
  const parent = texts.map((_, index) => index)
  const find = (index: number): number => {
    const next = parent[index]
    if (next === undefined || next === index) return index
    const root = find(next)
    parent[index] = root
    return root
  }
  for (let left = 0; left < texts.length; left += 1) {
    for (let right = left + 1; right < texts.length; right += 1) {
      const a = vectors[left]
      const b = vectors[right]
      if (a !== undefined && b !== undefined && cosine(a, b) >= threshold) parent[find(left)] = find(right)
    }
  }
  const groups = new Map<number, number[]>()
  for (let index = 0; index < texts.length; index += 1) {
    const root = find(index)
    const group = groups.get(root) ?? []
    group.push(index)
    groups.set(root, group)
  }
  return [...groups.values()]
}
