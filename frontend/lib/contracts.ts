import { z } from "zod";

// Contracts mirrored from backend/app/schemas.py. Responses from FastAPI are validated at the
// BFF boundary so backend drift fails loudly here instead of breaking the UI.
export const IngestResponse = z.object({
  doc_id: z.string(),
  filename: z.string(),
  kind: z.string(),
  chunks: z.number(),
  ocr_images: z.number(),
  llm_fallback_images: z.number(),
});
export type IngestResponse = z.infer<typeof IngestResponse>;

export const QueryRequest = z.object({
  query: z.string().min(1).max(2000),
  top_k: z.number().int().min(1).max(50).default(5),
  mode: z.enum(["hybrid", "dense", "bm25"]).default("hybrid"),
  rerank: z.boolean().default(false),
  answer: z.boolean().default(false),
});
export type QueryRequest = z.infer<typeof QueryRequest>;

export const Hit = z.object({
  chunk_id: z.string(),
  doc_id: z.string(),
  filename: z.string(),
  page: z.number().nullable(),
  text: z.string(),
  score: z.number(),
  source: z.enum(["text", "ocr", "llm"]),
  sources_matched: z.array(z.string()),
});
export type Hit = z.infer<typeof Hit>;

export const QueryResponse = z.object({
  hits: z.array(Hit),
  answer: z.string().nullable().optional(),
  latency_ms: z.record(z.string(), z.number()),
});
export type QueryResponse = z.infer<typeof QueryResponse>;

export const MAX_UPLOAD_BYTES = 50 * 1024 * 1024;
