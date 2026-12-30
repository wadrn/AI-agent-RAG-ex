/** Split a newline-delimited JSON buffer plus a newly arrived chunk into events and the unfinished remainder. */
export function parseNdjson(buffer: string, chunk: string): { events: unknown[]; rest: string } {
  const lines = (buffer + chunk).split("\n");
  const rest = lines.pop() ?? "";
  const events: unknown[] = [];
  for (const line of lines) {
    const trimmed = line.trim();
    if (trimmed) events.push(JSON.parse(trimmed));
  }
  return { events, rest };
}

/** Reads a response body as it arrives and yields one object per completed line. */
export async function* readNdjson<T>(body: ReadableStream<Uint8Array>): AsyncGenerator<T> {
  const reader = body.getReader();
  const decoder = new TextDecoder();
  let rest = "";
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      const parsed = parseNdjson(rest, decoder.decode(value, { stream: true }));
      rest = parsed.rest;
      for (const event of parsed.events) yield event as T;
    }
    // Whatever is left when the stream ends is a complete line that simply had no newline after it.
    const last = (rest + decoder.decode()).trim();
    if (last) yield JSON.parse(last) as T;
  } finally {
    reader.releaseLock();
  }
}
