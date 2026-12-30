import type { Health, PageResponse, Turn } from "./types";

export class ApiError extends Error {
  constructor(
    public status: number,
    public code: string,
    message: string,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

/** FastAPI puts a readable message in `detail`; turn anything else into a generic one. */
async function checked(response: Response): Promise<Response> {
  if (response.ok) return response;
  let code = "http_error";
  let message = `后端返回了 HTTP ${response.status}`;
  try {
    const body = (await response.json()) as { detail?: string | { code?: string; message?: string } };
    const detail = typeof body.detail === "string" ? body.detail : body.detail?.message;
    const nested = typeof body.detail === "object" ? body.detail?.code : undefined;
    if (detail) message = detail;
    if (nested) code = nested;
  } catch {
    // keep the generic message
  }
  throw new ApiError(response.status, code, message);
}

export async function fetchHealth(signal?: AbortSignal): Promise<Health> {
  return (await checked(await fetch("/api/health", { signal }))).json();
}

export async function fetchPage(docId: string, ordinal: number, signal?: AbortSignal): Promise<PageResponse> {
  return (await checked(await fetch(`/api/documents/${docId}/pages/${ordinal}`, { signal }))).json();
}

export async function streamChat(question: string, history: Turn[], signal: AbortSignal): Promise<Response> {
  return checked(
    await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, history }),
      signal,
    }),
  );
}
