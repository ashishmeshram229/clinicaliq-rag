/**
 * Convenience script: POSTs the sample corpus to a running API server's
 * /api/ingest endpoint. Useful for manually trying the UI/API against the
 * bundled sample documents without writing curl commands.
 *
 * Usage: npm run ingest:sample  (with the server already running)
 */
import { SAMPLE_DOCS_DIR } from "./load-sample-corpus.js";

const PORT = process.env.PORT || "8080";
const url = `http://localhost:${PORT}/api/ingest`;

async function main() {
  console.log(`POST ${url} { directory: ${SAMPLE_DOCS_DIR} }`);
  const res = await fetch(url, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ directory: SAMPLE_DOCS_DIR }),
  });
  const body = await res.json();
  console.log(res.status, body);
}

main().catch((err) => {
  console.error("Ingest failed:", err);
  process.exit(1);
});
