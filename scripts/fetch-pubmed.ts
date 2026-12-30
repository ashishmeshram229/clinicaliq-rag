/**
 * PubMed Abstract Fetcher
 *
 * Downloads ~1000 real medical research abstracts from NCBI PubMed API
 * across 5 clinical domains and saves them as JSON files for RAG ingestion.
 *
 * Usage:
 *   cd scripts && npx tsx fetch-pubmed.ts
 *   NCBI_API_KEY=<key> npx tsx fetch-pubmed.ts   # higher rate limit (10/s vs 3/s)
 *
 * Output: packages/server/data/pubmed/{topic}.json
 *
 * Rate limits:
 *   Without API key: 3 requests/second
 *   With NCBI_API_KEY: 10 requests/second
 *   Get a free key at: https://www.ncbi.nlm.nih.gov/account/
 */

import { writeFile, mkdir } from "node:fs/promises";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = dirname(fileURLToPath(import.meta.url));
const OUTPUT_DIR = join(__dirname, "..", "packages", "server", "data", "pubmed");
const API_KEY = process.env.NCBI_API_KEY || "";
const DELAY_MS = API_KEY ? 110 : 340; // respect NCBI rate limits
const BASE_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils";

const TOPICS: { name: string; query: string; maxResults: number }[] = [
  {
    name: "cardiovascular",
    query:
      "cardiovascular diseases[MeSH Terms] AND treatment[Title/Abstract] AND hasabstract[filter] AND 2020:2024[pdat]",
    maxResults: 200,
  },
  {
    name: "diabetes",
    query:
      "diabetes mellitus, type 2[MeSH Terms] AND treatment[Title/Abstract] AND hasabstract[filter] AND 2020:2024[pdat]",
    maxResults: 200,
  },
  {
    name: "cancer",
    query:
      "neoplasms[MeSH Terms] AND immunotherapy[MeSH Terms] AND hasabstract[filter] AND 2020:2024[pdat]",
    maxResults: 200,
  },
  {
    name: "mental_health",
    query:
      "depressive disorder[MeSH Terms] AND treatment[Title/Abstract] AND hasabstract[filter] AND 2020:2024[pdat]",
    maxResults: 200,
  },
  {
    name: "infectious",
    query:
      "COVID-19[MeSH Terms] AND treatment[Title/Abstract] AND hasabstract[filter] AND 2021:2024[pdat]",
    maxResults: 200,
  },
];

interface PubMedArticle {
  pmid: string;
  title: string;
  abstract: string;
  year: number;
  journal: string;
  authors: string[];
  meshTerms: string[];
  doi: string;
  topic: string;
}

async function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function fetchWithRetry(url: string, retries = 3): Promise<string> {
  for (let i = 0; i < retries; i++) {
    try {
      const response = await fetch(url);
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      return await response.text();
    } catch (err) {
      if (i === retries - 1) throw err;
      await sleep(2000 * (i + 1));
    }
  }
  return "";
}

async function searchPubMed(query: string, maxResults: number): Promise<string[]> {
  const params = new URLSearchParams({
    db: "pubmed",
    term: query,
    retmax: String(maxResults),
    retmode: "json",
    sort: "relevance",
    ...(API_KEY ? { api_key: API_KEY } : {}),
  });

  const url = `${BASE_URL}/esearch.fcgi?${params}`;
  const raw = await fetchWithRetry(url);
  await sleep(DELAY_MS);

  const data = JSON.parse(raw) as { esearchresult?: { idlist?: string[] } };
  return data.esearchresult?.idlist ?? [];
}

function extractFirst(xml: string, tag: string): string {
  const match = xml.match(new RegExp(`<${tag}(?:[^>]*)>([\\s\\S]*?)<\\/${tag}>`, "i"));
  return match ? match[1].replace(/<[^>]+>/g, " ").replace(/\s+/g, " ").trim() : "";
}

function extractAll(xml: string, tag: string): string[] {
  const regex = new RegExp(`<${tag}(?:[^>]*)>([\\s\\S]*?)<\\/${tag}>`, "gi");
  const results: string[] = [];
  let match: RegExpExecArray | null;
  while ((match = regex.exec(xml)) !== null) {
    const text = match[1].replace(/<[^>]+>/g, " ").replace(/\s+/g, " ").trim();
    if (text) results.push(text);
  }
  return results;
}

function extractAbstract(articleXml: string): string {
  // Handle both simple and labeled/structured abstracts
  const regex = /<AbstractText(?:[^>]*)>([\s\S]*?)<\/AbstractText>/gi;
  const parts: string[] = [];
  let match: RegExpExecArray | null;

  // Check for labeled sections (BACKGROUND, METHODS, etc.)
  const labeledRegex = /<AbstractText[^>]*Label="([^"]+)"[^>]*>([\s\S]*?)<\/AbstractText>/gi;
  const labeled: string[] = [];
  while ((match = labeledRegex.exec(articleXml)) !== null) {
    const label = match[1].trim();
    const text = match[2].replace(/<[^>]+>/g, " ").replace(/\s+/g, " ").trim();
    if (text) labeled.push(`${label}: ${text}`);
  }

  if (labeled.length > 0) return labeled.join(" ");

  // Plain abstract
  while ((match = regex.exec(articleXml)) !== null) {
    const text = match[1].replace(/<[^>]+>/g, " ").replace(/\s+/g, " ").trim();
    if (text) parts.push(text);
  }
  return parts.join(" ");
}

function extractYear(articleXml: string): number {
  const yearMatch = articleXml.match(/<PubDate[^>]*>[\s\S]*?<Year>(\d{4})<\/Year>/);
  if (yearMatch) return parseInt(yearMatch[1], 10);
  const medlineMatch = articleXml.match(/<MedlineDate>(\d{4})/);
  if (medlineMatch) return parseInt(medlineMatch[1], 10);
  return 0;
}

function extractAuthors(articleXml: string): string[] {
  const regex = /<Author[^>]*>[\s\S]*?<LastName>([\s\S]*?)<\/LastName>/gi;
  const authors: string[] = [];
  let match: RegExpExecArray | null;
  while ((match = regex.exec(articleXml)) !== null) {
    const name = match[1].replace(/<[^>]+>/g, "").trim();
    if (name) authors.push(name);
  }
  return authors.slice(0, 6); // cap at 6 authors
}

function extractDOI(articleXml: string): string {
  const match = articleXml.match(/<ArticleId IdType="doi">([^<]+)<\/ArticleId>/i);
  return match ? match[1].trim() : "";
}

function parsePubMedXML(xml: string, topic: string): PubMedArticle[] {
  const articles: PubMedArticle[] = [];
  const articleRegex = /<PubmedArticle>([\s\S]*?)<\/PubmedArticle>/g;
  let match: RegExpExecArray | null;

  while ((match = articleRegex.exec(xml)) !== null) {
    const articleXml = match[1];

    const pmid = extractFirst(articleXml, "PMID");
    const title = extractFirst(articleXml, "ArticleTitle");
    const abstract = extractAbstract(articleXml);
    const year = extractYear(articleXml);
    const journal =
      extractFirst(articleXml, "ISOAbbreviation") ||
      extractFirst(articleXml, "Title");
    const authors = extractAuthors(articleXml);
    const meshTerms = extractAll(articleXml, "DescriptorName").slice(0, 8);
    const doi = extractDOI(articleXml);

    if (!abstract || abstract.length < 80) continue;
    if (!title || !pmid) continue;

    articles.push({
      pmid,
      title,
      abstract,
      year,
      journal,
      authors,
      meshTerms,
      doi,
      topic,
    });
  }

  return articles;
}

async function fetchArticles(pmids: string[], topic: string): Promise<PubMedArticle[]> {
  const articles: PubMedArticle[] = [];
  const batchSize = 100;

  for (let i = 0; i < pmids.length; i += batchSize) {
    const batch = pmids.slice(i, i + batchSize);
    const params = new URLSearchParams({
      db: "pubmed",
      id: batch.join(","),
      rettype: "abstract",
      retmode: "xml",
      ...(API_KEY ? { api_key: API_KEY } : {}),
    });

    const url = `${BASE_URL}/efetch.fcgi?${params}`;
    process.stdout.write(`  Fetching batch ${Math.floor(i / batchSize) + 1}/${Math.ceil(pmids.length / batchSize)}...`);

    try {
      const xml = await fetchWithRetry(url);
      const parsed = parsePubMedXML(xml, topic);
      articles.push(...parsed);
      process.stdout.write(` ${parsed.length} articles\n`);
    } catch (err) {
      process.stdout.write(` ERROR: ${err}\n`);
    }

    await sleep(DELAY_MS);
  }

  return articles;
}

async function main() {
  console.log("PubMed Abstract Fetcher");
  console.log("=======================");
  console.log(
    `API key: ${API_KEY ? "configured (10 req/s)" : "not set (3 req/s — add NCBI_API_KEY for faster fetching)"}`
  );
  console.log(`Output: ${OUTPUT_DIR}\n`);

  await mkdir(OUTPUT_DIR, { recursive: true });

  let totalFetched = 0;

  for (const topic of TOPICS) {
    console.log(`\nTopic: ${topic.name}`);
    console.log(`Query: ${topic.query}`);

    const pmids = await searchPubMed(topic.query, topic.maxResults);
    console.log(`  Found ${pmids.length} articles`);

    if (pmids.length === 0) continue;

    const articles = await fetchArticles(pmids, topic.name);
    console.log(`  Parsed ${articles.length} articles with abstracts`);

    const outPath = join(OUTPUT_DIR, `${topic.name}.json`);
    await writeFile(outPath, JSON.stringify(articles, null, 2), "utf-8");
    console.log(`  Saved to ${outPath}`);

    totalFetched += articles.length;
  }

  console.log(`\n✓ Done! Fetched ${totalFetched} articles total.`);
  console.log(`\nNext steps:`);
  console.log(`  1. Start the server: npm run dev:server`);
  console.log(`  2. POST /api/ingest { "source": "pubmed" }`);
  console.log(`  3. Or click "Load Medical Literature" in the UI`);
}

main().catch((err) => {
  console.error("Error:", err);
  process.exit(1);
});
