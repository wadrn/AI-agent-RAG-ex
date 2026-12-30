export type AnswerMode = "llm" | "offline" | "degraded";

export type Stage = "rewrite" | "retrieve";

/** One retrieved chunk, exactly as the backend reports it: `text[start:end]` of the page it lives on. */
export interface SourceItem {
  n: number;
  chunk_id: number;
  doc_id: string;
  title: string;
  page: number | null;
  page_ordinal: number;
  section: string[];
  start: number;
  end: number;
  snippet: string;
  similarity: number;
  keyword_score: number;
  via: string[];
}

export interface DoneMeta {
  mode: AnswerMode;
  cited: number[];
  invalid_citations: number[];
  truncated: boolean;
  usage: { input_tokens: number; output_tokens: number };
  latency_ms: number;
  first_token_ms: number | null;
  model: string | null;
}

/** The NDJSON events `POST /api/chat` streams back, in the order they can arrive. */
export type ChatEvent =
  | { type: "status"; stage: Stage }
  | { type: "sources"; items: SourceItem[]; query: string | null; timings: Record<string, number> }
  | { type: "delta"; text: string }
  | { type: "degraded"; code: string; message: string }
  | { type: "refuse"; message: string; nearest: SourceItem[]; latency_ms: number }
  | { type: "error"; code: string; message: string; partial: boolean }
  | { type: "done" } & DoneMeta;

export interface Health {
  answer_mode: AnswerMode;
  configured_for_llm: boolean;
  model: string | null;
  embedder: string | null;
  documents: number;
  chunks: number;
  ready: boolean;
  problems: { source: string; message: string }[];
  next_step: string | null;
}

export interface PageResponse {
  doc_id: string;
  title: string;
  page_count: number;
  ordinal: number;
  text: string;
}

export interface Turn {
  role: "user" | "assistant";
  content: string;
}
