import { useState } from "react";
import type { QueryMode, QueryResult } from "./types.js";

const MODES: { value: QueryMode; label: string }[] = [
  { value: "baseline", label: "Baseline (dense only)" },
  { value: "hybrid", label: "Hybrid (BM25 + dense)" },
  { value: "hybrid+rerank", label: "Hybrid + Rerank (full pipeline)" },
];

export default function App() {
  const [query, setQuery] = useState("");
  const [mode, setMode] = useState<QueryMode>("hybrid+rerank");
  const [result, setResult] = useState<QueryResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [ingestStatus, setIngestStatus] = useState<string | null>(null);

  async function runQuery(e: React.FormEvent) {
    e.preventDefault();
    if (!query.trim()) return;
    setLoading(true);
    setError(null);
    try {
      const res = await fetch("/api/query", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ query, mode }),
      });
      const body = await res.json();
      if (!res.ok) throw new Error(body.error ? JSON.stringify(body.error) : "Query failed");
      setResult(body);
    } catch (err: any) {
      setError(err.message ?? String(err));
    } finally {
      setLoading(false);
    }
  }

  async function ingestSampleCorpus() {
    setIngestStatus("Ingesting sample documents...");
    try {
      const res = await fetch("/api/ingest", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ directory: "data/sample-docs" }),
      });
      const body = await res.json();
      if (!res.ok) throw new Error(body.error ? JSON.stringify(body.error) : "Ingest failed");
      setIngestStatus(`Ingested ${body.ingestedDocs} docs -> ${body.chunkCount} chunks.`);
    } catch (err: any) {
      setIngestStatus(`Error: ${err.message ?? String(err)}`);
    }
  }

  const totalMs = result?.timings.totalMs ?? 0;
  const latencyClass = totalMs < 2000 ? "badge badge-good" : "badge badge-warn";

  return (
    <div className="page">
      <header className="header">
        <h1>Enterprise RAG Platform</h1>
        <p className="subtitle">
          Hybrid search &middot; semantic chunking &middot; cross-encoder re-ranking &middot; citation grounding
        </p>
      </header>

      <section className="ingest-bar">
        <button onClick={ingestSampleCorpus} className="secondary-btn">
          Ingest sample corpus
        </button>
        {ingestStatus && <span className="ingest-status">{ingestStatus}</span>}
      </section>

      <form onSubmit={runQuery} className="query-form">
        <input
          type="text"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="Ask a question about the indexed documents..."
          className="query-input"
        />
        <select value={mode} onChange={(e) => setMode(e.target.value as QueryMode)} className="mode-select">
          {MODES.map((m) => (
            <option key={m.value} value={m.value}>
              {m.label}
            </option>
          ))}
        </select>
        <button type="submit" disabled={loading} className="primary-btn">
          {loading ? "Searching..." : "Search"}
        </button>
      </form>

      {error && <div className="error-box">{error}</div>}

      {result && (
        <section className="results">
          <div className="results-header">
            <span className={latencyClass}>{totalMs.toFixed(0)} ms total</span>
            <span className="badge">{result.mode}</span>
            <span className="timing-detail">
              embed {result.timings.embedMs.toFixed(1)}ms · dense {result.timings.denseSearchMs.toFixed(1)}ms ·
              sparse {result.timings.sparseSearchMs.toFixed(1)}ms · fuse {result.timings.fusionMs.toFixed(1)}ms ·
              rerank {result.timings.rerankMs.toFixed(1)}ms
            </span>
          </div>

          <div className="answer-box">
            <h2>Answer</h2>
            <pre className="answer-text">{result.answer}</pre>
          </div>

          <div className="citations-box">
            <h2>Citations</h2>
            {result.citations.length === 0 && <p>No citations found.</p>}
            <ul className="citation-list">
              {result.citations.map((c, i) => (
                <li key={c.chunkId} className={c.grounded ? "citation grounded" : "citation ungrounded"}>
                  <div className="citation-header">
                    <span className="citation-index">[{i + 1}]</span>
                    <span className="citation-doc">{c.docTitle}</span>
                    <span className="citation-score">score {c.score.toFixed(3)}</span>
                    <span className={c.grounded ? "grounded-tag" : "ungrounded-tag"}>
                      {c.grounded ? "grounded" : "low overlap"}
                    </span>
                  </div>
                  <p className="citation-snippet">{c.snippet}</p>
                </li>
              ))}
            </ul>
          </div>
        </section>
      )}
    </div>
  );
}
