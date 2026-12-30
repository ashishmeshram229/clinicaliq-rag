import { useState, useEffect, useRef, useCallback } from "react";
import ReactMarkdown from "react-markdown";
import type {
  ChatMessage,
  Citation,
  HealthResponse,
  MetadataFilter,
  QueryMode,
  QueryTimings,
  StreamEventType,
  QueryResult,
} from "./types.js";
import { MODES, TOPICS } from "./types.js";

// ── Helpers ──────────────────────────────────────────────────────────────────

function nanoid(): string {
  return Math.random().toString(36).slice(2, 11);
}

function formatMs(ms: number | undefined): string {
  if (!ms) return "0ms";
  if (ms < 1000) return `${ms.toFixed(0)}ms`;
  return `${(ms / 1000).toFixed(1)}s`;
}

// ── Sub-components ────────────────────────────────────────────────────────────

function SourceCard({ citation, index }: { citation: Citation; index: number }) {
  const [expanded, setExpanded] = useState(false);
  const meta = citation.metadata;
  const year = meta?.year;
  const journal = meta?.journal;
  const authors = meta?.authors;
  const doi = meta?.doi;

  return (
    <div className={`source-card ${citation.grounded ? "grounded" : "ungrounded"}`}>
      <button className="source-card-header" onClick={() => setExpanded((x) => !x)}>
        <span className="source-index">[{index + 1}]</span>
        <span className="source-title">{citation.docTitle}</span>
        <span className="source-meta-inline">
          {journal && <span className="source-journal">{journal}</span>}
          {year && <span className="source-year">{year}</span>}
        </span>
        <span className="source-score">{citation.score.toFixed(3)}</span>
        <span className={citation.grounded ? "tag tag-green" : "tag tag-amber"}>
          {citation.grounded ? "grounded" : "low overlap"}
        </span>
        <span className={`chevron ${expanded ? "chevron-up" : ""}`}>▾</span>
      </button>

      {expanded && (
        <div className="source-card-body">
          <p className="source-snippet">{citation.snippet}</p>
          {authors && authors.length > 0 && (
            <p className="source-authors">{authors.join(", ")}</p>
          )}
          {doi && (
            <a
              href={`https://doi.org/${doi}`}
              target="_blank"
              rel="noopener noreferrer"
              className="source-doi"
            >
              DOI: {doi}
            </a>
          )}
          {meta?.meshTerms && Array.isArray(meta.meshTerms) && meta.meshTerms.length > 0 && (
            <div className="mesh-terms">
              {(meta.meshTerms as string[]).map((t) => (
                <span key={t} className="mesh-tag">
                  {t}
                </span>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
}

function TimingBar({ timings }: { timings: QueryTimings }) {
  const steps = [
    { label: "embed", ms: timings.embedMs },
    { label: "dense", ms: timings.denseSearchMs },
    { label: "sparse", ms: timings.sparseSearchMs },
    { label: "fuse", ms: timings.fusionMs },
    { label: "rerank", ms: timings.rerankMs },
    { label: "llm", ms: timings.llmMs ?? 0 },
  ].filter((s) => s.ms > 0);

  return (
    <div className="timing-bar">
      <span className="timing-total">{formatMs(timings.totalMs)}</span>
      {steps.map((s) => (
        <span key={s.label} className="timing-step">
          {s.label} {formatMs(s.ms)}
        </span>
      ))}
    </div>
  );
}

function AssistantMessage({ msg }: { msg: ChatMessage }) {
  const [showSources, setShowSources] = useState(false);

  return (
    <div className="message assistant-message">
      {msg.status && msg.isStreaming && (
        <div className="status-row">
          <span className="spinner" />
          <span className="status-text">{msg.status}</span>
        </div>
      )}

      {msg.content && (
        <div className="answer-content">
          <ReactMarkdown>{msg.content}</ReactMarkdown>
          {msg.isStreaming && <span className="cursor" />}
        </div>
      )}

      {!msg.isStreaming && msg.citations && msg.citations.length > 0 && (
        <div className="sources-section">
          <button
            className="toggle-sources"
            onClick={() => setShowSources((x) => !x)}
          >
            {showSources ? "Hide" : "Show"} {msg.citations.length} source
            {msg.citations.length !== 1 ? "s" : ""}
            {msg.llmGenerated && <span className="tag tag-blue llm-tag">AI</span>}
          </button>

          {showSources && (
            <div className="sources-list">
              {msg.citations.map((c, i) => (
                <SourceCard key={c.chunkId} citation={c} index={i} />
              ))}
            </div>
          )}
        </div>
      )}

      {!msg.isStreaming && msg.timings && (
        <TimingBar timings={msg.timings} />
      )}

      {msg.error && <div className="error-inline">{msg.error}</div>}
    </div>
  );
}

// ── Main App ─────────────────────────────────────────────────────────────────

export default function App() {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState("");
  const [mode, setMode] = useState<QueryMode>("hybrid+rerank");
  const [expand, setExpand] = useState(false);
  const [filters, setFilters] = useState<MetadataFilter>({});
  const [isLoading, setIsLoading] = useState(false);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [ingestStatus, setIngestStatus] = useState<string | null>(null);
  const chatEndRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLTextAreaElement>(null);

  // Load health on mount
  useEffect(() => {
    fetch("/api/health")
      .then((r) => r.json())
      .then((data: HealthResponse) => setHealth(data))
      .catch(() => {});
  }, []);

  // Auto-scroll to bottom
  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  const ingest = useCallback(async (source: "pubmed" | "sample") => {
    setIngestStatus("Ingesting...");
    try {
      const res = await fetch("/api/ingest", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ source }),
      });
      const body = await res.json();
      if (!res.ok) throw new Error(body.error || "Ingest failed");
      const topicSummary = body.topicCounts
        ? ` (${Object.entries(body.topicCounts as Record<string, number>)
            .map(([k, v]) => `${k}: ${v}`)
            .join(", ")})`
        : "";
      setIngestStatus(`Loaded ${body.ingestedDocs} docs → ${body.chunkCount} chunks${topicSummary}`);
      // Refresh health
      const h = await fetch("/api/health").then((r) => r.json());
      setHealth(h);
    } catch (err: unknown) {
      setIngestStatus(`Error: ${err instanceof Error ? err.message : String(err)}`);
    }
  }, []);

  const sendMessage = useCallback(async () => {
    const query = input.trim();
    if (!query || isLoading) return;
    setInput("");
    setIsLoading(true);

    const userMsg: ChatMessage = { id: nanoid(), role: "user", content: query };
    const assistantMsgId = nanoid();
    const assistantMsg: ChatMessage = {
      id: assistantMsgId,
      role: "assistant",
      content: "",
      status: "Connecting...",
      isStreaming: true,
    };

    setMessages((prev) => [...prev, userMsg, assistantMsg]);

    const updateAssistant = (patch: Partial<ChatMessage>) => {
      setMessages((prev) =>
        prev.map((m) => (m.id === assistantMsgId ? { ...m, ...patch } : m))
      );
    };

    try {
      const body = {
        query,
        mode,
        expand,
        filters: Object.keys(filters).length > 0 ? filters : undefined,
      };

      const res = await fetch("/api/query/stream", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify(body),
      });

      if (!res.ok) {
        const err = await res.json();
        throw new Error(err.error || "Stream request failed");
      }

      const reader = res.body!.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      let accContent = "";
      let citations: Citation[] = [];
      let timings: QueryTimings | undefined;
      let llmGenerated = false;
      let expandedQueries: string[] | undefined;

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split("\n");
        buffer = lines.pop() ?? "";

        for (const line of lines) {
          if (!line.startsWith("data: ")) continue;
          let event: StreamEventType;
          try {
            event = JSON.parse(line.slice(6)) as StreamEventType;
          } catch {
            continue;
          }

          if (event.type === "status") {
            updateAssistant({ status: event.message });
          } else if (event.type === "sources") {
            citations = event.citations;
            updateAssistant({ citations, status: undefined });
          } else if (event.type === "token") {
            accContent += event.text;
            updateAssistant({ content: accContent, status: undefined });
          } else if (event.type === "done") {
            timings = event.timings;
            llmGenerated = event.llmGenerated;
            expandedQueries = event.expandedQueries;
          } else if (event.type === "error") {
            throw new Error(event.message);
          }
        }
      }

      updateAssistant({
        content: accContent,
        citations,
        timings,
        llmGenerated,
        expandedQueries,
        isStreaming: false,
        status: undefined,
      });
    } catch (err: unknown) {
      updateAssistant({
        isStreaming: false,
        status: undefined,
        error: err instanceof Error ? err.message : String(err),
      });
    } finally {
      setIsLoading(false);
      inputRef.current?.focus();
    }
  }, [input, mode, expand, filters, isLoading]);

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendMessage();
    }
  };

  const clearChat = () => setMessages([]);

  const exampleQueries = [
    "What are the first-line treatments for type 2 diabetes?",
    "How effective are checkpoint inhibitors for lung cancer?",
    "What lifestyle changes reduce cardiovascular disease risk?",
    "What are the treatment options for major depressive disorder?",
    "How effective is remdesivir for COVID-19 treatment?",
  ];

  return (
    <div className="app-layout">
      {/* Sidebar */}
      <aside className="sidebar">
        <div className="sidebar-header">
          <div className="logo">
            <span className="logo-icon">⚕</span>
            <div>
              <div className="logo-name">ClinicalIQ</div>
              <div className="logo-sub">Medical Literature AI</div>
            </div>
          </div>
        </div>

        {/* Corpus status */}
        <div className="sidebar-section">
          <div className="section-label">Corpus</div>
          {health ? (
            <div className="corpus-stats">
              <div className="stat-row">
                <span className="stat-label">Chunks indexed</span>
                <span className="stat-value">{health.corpusSize.toLocaleString()}</span>
              </div>
              {Object.entries(health.topicCounts).map(([topic, count]) => (
                <div key={topic} className="stat-row">
                  <span className="stat-label">{topic}</span>
                  <span className="stat-value">{count}</span>
                </div>
              ))}
              <div className="stat-row">
                <span className="stat-label">LLM</span>
                <span className={`stat-value ${health.llmEnabled ? "text-green" : "text-muted"}`}>
                  {health.llmEnabled ? health.llmModel : "disabled"}
                </span>
              </div>
            </div>
          ) : (
            <div className="text-muted text-sm">Loading...</div>
          )}
        </div>

        {/* Ingest buttons */}
        <div className="sidebar-section">
          <div className="section-label">Load Data</div>
          <button
            className="sidebar-btn primary"
            onClick={() => ingest("pubmed")}
          >
            Load Medical Literature
          </button>
          <button
            className="sidebar-btn"
            onClick={() => ingest("sample")}
          >
            Load Sample Docs
          </button>
          {ingestStatus && (
            <div className="ingest-status">{ingestStatus}</div>
          )}
        </div>

        {/* Filters */}
        <div className="sidebar-section">
          <div className="section-label">Filters</div>
          <label className="filter-label">Topic</label>
          <select
            className="filter-select"
            value={filters.topic || ""}
            onChange={(e) =>
              setFilters((f) => ({ ...f, topic: e.target.value || undefined }))
            }
          >
            {TOPICS.map((t) => (
              <option key={t.value} value={t.value}>
                {t.label}
              </option>
            ))}
          </select>

          <label className="filter-label">Year range</label>
          <div className="year-range">
            <input
              type="number"
              className="year-input"
              placeholder="From"
              min={1990}
              max={2025}
              value={filters.yearFrom || ""}
              onChange={(e) =>
                setFilters((f) => ({
                  ...f,
                  yearFrom: e.target.value ? parseInt(e.target.value) : undefined,
                }))
              }
            />
            <span className="year-sep">–</span>
            <input
              type="number"
              className="year-input"
              placeholder="To"
              min={1990}
              max={2025}
              value={filters.yearTo || ""}
              onChange={(e) =>
                setFilters((f) => ({
                  ...f,
                  yearTo: e.target.value ? parseInt(e.target.value) : undefined,
                }))
              }
            />
          </div>
        </div>

        {/* Pipeline mode */}
        <div className="sidebar-section">
          <div className="section-label">Retrieval Mode</div>
          <div className="mode-list">
            {MODES.map((m) => (
              <button
                key={m.value}
                className={`mode-btn ${mode === m.value ? "active" : ""}`}
                onClick={() => setMode(m.value)}
              >
                <span className="mode-name">{m.label}</span>
                <span className="mode-desc">{m.description}</span>
              </button>
            ))}
          </div>

          <label className="toggle-row">
            <input
              type="checkbox"
              checked={expand}
              onChange={(e) => setExpand(e.target.checked)}
            />
            <span className="toggle-label">Query expansion</span>
          </label>
        </div>
      </aside>

      {/* Main chat area */}
      <main className="chat-area">
        <div className="chat-header">
          <h1 className="chat-title">Medical Research Assistant</h1>
          {messages.length > 0 && (
            <button className="clear-btn" onClick={clearChat}>
              Clear chat
            </button>
          )}
        </div>

        <div className="messages-container">
          {messages.length === 0 ? (
            <div className="empty-state">
              <div className="empty-icon">🔬</div>
              <h2 className="empty-title">Ask about medical literature</h2>
              <p className="empty-sub">
                ClinicalIQ searches peer-reviewed research to provide evidence-based answers
                with citations.
              </p>
              <div className="example-queries">
                {exampleQueries.map((q) => (
                  <button
                    key={q}
                    className="example-btn"
                    onClick={() => {
                      setInput(q);
                      inputRef.current?.focus();
                    }}
                  >
                    {q}
                  </button>
                ))}
              </div>
            </div>
          ) : (
            <div className="messages-list">
              {messages.map((msg) => (
                <div key={msg.id} className={`message-wrapper ${msg.role}`}>
                  {msg.role === "user" ? (
                    <div className="user-message">{msg.content}</div>
                  ) : (
                    <AssistantMessage msg={msg} />
                  )}
                </div>
              ))}
            </div>
          )}
          <div ref={chatEndRef} />
        </div>

        {/* Input area */}
        <div className="input-area">
          <div className="input-wrapper">
            <textarea
              ref={inputRef}
              className="chat-input"
              placeholder="Ask a clinical question... (Enter to send, Shift+Enter for newline)"
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={handleKeyDown}
              rows={1}
              disabled={isLoading}
            />
            <button
              className="send-btn"
              onClick={sendMessage}
              disabled={!input.trim() || isLoading}
            >
              {isLoading ? (
                <span className="spinner-sm" />
              ) : (
                <svg width="20" height="20" viewBox="0 0 24 24" fill="currentColor">
                  <path d="M2.01 21L23 12 2.01 3 2 10l15 2-15 2z" />
                </svg>
              )}
            </button>
          </div>
          <div className="input-hint">
            {mode} mode
            {filters.topic ? ` · ${filters.topic}` : ""}
            {expand ? " · query expansion on" : ""}
            {health?.llmEnabled ? ` · ${health.llmModel}` : " · extractive mode"}
          </div>
        </div>
      </main>
    </div>
  );
}
