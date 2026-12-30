import { readFile, readdir } from "node:fs/promises";
import { join, extname } from "node:path";
import type { SourceDocument } from "../types/index.js";

export interface PubMedArticle {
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

/**
 * Loads PubMed JSON files from a directory into SourceDocument format.
 * Each JSON file should be an array of PubMedArticle objects (one per topic).
 * Skips articles with missing or very short abstracts.
 */
export async function loadPubMedDocuments(
  dataDir: string
): Promise<{ docs: SourceDocument[]; topicCounts: Record<string, number> }> {
  const topicCounts: Record<string, number> = {};
  const docs: SourceDocument[] = [];

  let files: string[];
  try {
    files = await readdir(dataDir);
  } catch {
    return { docs, topicCounts };
  }

  const jsonFiles = files.filter((f) => extname(f).toLowerCase() === ".json");

  for (const file of jsonFiles) {
    const filePath = join(dataDir, file);
    let articles: PubMedArticle[];
    try {
      const raw = await readFile(filePath, "utf-8");
      articles = JSON.parse(raw) as PubMedArticle[];
    } catch {
      continue;
    }

    for (const article of articles) {
      if (!article.abstract || article.abstract.trim().length < 80) continue;
      if (!article.title) continue;

      const text = `${article.title}\n\n${article.abstract}`;
      const topic = article.topic || "general";
      topicCounts[topic] = (topicCounts[topic] || 0) + 1;

      docs.push({
        id: `pubmed_${article.pmid}`,
        title: article.title,
        path: `pubmed://${article.pmid}`,
        mimeType: "text/plain",
        text,
        metadata: {
          pmid: article.pmid,
          year: article.year,
          journal: article.journal,
          authors: article.authors,
          meshTerms: article.meshTerms,
          doi: article.doi,
          topic,
          source: "pubmed",
        },
      });
    }
  }

  return { docs, topicCounts };
}
