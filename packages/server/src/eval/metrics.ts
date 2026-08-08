export function percentile(sorted: number[], p: number): number {
  if (sorted.length === 0) return 0;
  const idx = Math.min(sorted.length - 1, Math.floor((p / 100) * sorted.length));
  return sorted[idx];
}

export function mean(values: number[]): number {
  if (values.length === 0) return 0;
  return values.reduce((a, b) => a + b, 0) / values.length;
}

/** Precision@k: fraction of the top-k results that are relevant. */
export function precisionAtK(retrievedDocTitles: string[], relevantDocs: Set<string>, k: number): number {
  const top = retrievedDocTitles.slice(0, k);
  if (top.length === 0) return 0;
  const hits = top.filter((t) => relevantDocs.has(t)).length;
  return hits / top.length;
}

/**
 * NDCG@k with binary relevance, normalized against the number of relevant
 * chunks actually present in the top-k window (not the total corpus count,
 * which the caller doesn't know at the chunk level since one relevant
 * document can contribute multiple relevant chunks). This measures ranking
 * quality of the relevant items retrieved rather than absolute recall, and
 * is bounded in [0, 1] by construction.
 */
export function ndcgAtK(retrievedDocTitles: string[], relevantDocs: Set<string>, k: number): number {
  const top = retrievedDocTitles.slice(0, k);
  let dcg = 0;
  let hits = 0;
  top.forEach((title, i) => {
    const rel = relevantDocs.has(title) ? 1 : 0;
    if (rel) hits++;
    dcg += rel / Math.log2(i + 2);
  });
  if (hits === 0) return 0;
  let idcg = 0;
  for (let i = 0; i < hits; i++) idcg += 1 / Math.log2(i + 2);
  return idcg > 0 ? dcg / idcg : 0;
}

/** Mean Reciprocal Rank of the first relevant result. */
export function reciprocalRank(retrievedDocTitles: string[], relevantDocs: Set<string>): number {
  for (let i = 0; i < retrievedDocTitles.length; i++) {
    if (relevantDocs.has(retrievedDocTitles[i])) return 1 / (i + 1);
  }
  return 0;
}
