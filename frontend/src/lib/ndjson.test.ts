import { describe, expect, it } from "vitest";
import { parseNdjson, readNdjson } from "./ndjson";

describe("parseNdjson", () => {
  it("returns complete events and keeps the unfinished line for the next chunk", () => {
    const first = parseNdjson("", '{"type":"status"}\n{"type":"del');

    expect(first.events).toEqual([{ type: "status" }]);

    const second = parseNdjson(first.rest, 'ta","text":"你好"}\n\n');

    expect(second.events).toEqual([{ type: "delta", text: "你好" }]);
    expect(second.rest).toBe("");
  });

  it("tolerates CRLF line endings and holds back a last line that has no newline yet", () => {
    const parsed = parseNdjson("", '{"a":1}\r\n{"b":2}');

    expect(parsed.events).toEqual([{ a: 1 }]);
    expect(parsed.rest).toBe('{"b":2}');
  });

  it("rejects a line that is not JSON instead of silently dropping it", () => {
    expect(() => parseNdjson("", "{oops}\n")).toThrow();
  });
});

describe("readNdjson", () => {
  it("reassembles events even when a multi-byte character is split across chunks", async () => {
    const bytes = new TextEncoder().encode('{"type":"delta","text":"你好"}\n{"type":"done"}\n');
    const stream = new ReadableStream<Uint8Array>({
      start(controller) {
        for (const byte of bytes) controller.enqueue(new Uint8Array([byte]));
        controller.close();
      },
    });

    const events: unknown[] = [];
    for await (const event of readNdjson(stream)) events.push(event);

    expect(events).toEqual([{ type: "delta", text: "你好" }, { type: "done" }]);
  });

  it("still yields the last event when the stream ends without a trailing newline", async () => {
    const stream = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(new TextEncoder().encode('{"type":"delta","text":"好"}\n{"type":"done"}'));
        controller.close();
      },
    });

    const events: unknown[] = [];
    for await (const event of readNdjson(stream)) events.push(event);

    expect(events).toEqual([{ type: "delta", text: "好" }, { type: "done" }]);
  });
});
