import { describe, expect, it } from "vitest";
import type { ChatEvent, SourceItem } from "../api/types";
import { splitAnswer } from "./answer";
import { applyEvent, assistantMessage, settle, toHistory, userMessage, type Message } from "./chatState";
import { splitForHighlight, toUtf16Index } from "./text";

const source = (n: number): SourceItem => ({
  n,
  chunk_id: n * 100,
  doc_id: "d1",
  title: "星岚耳机 X3 用户手册",
  page: null,
  page_ordinal: 0,
  section: ["星岚耳机 X3 用户手册", "防水"],
  start: 0,
  end: 12,
  snippet: "防护等级 IPX5。",
  similarity: 0.6,
  keyword_score: 3.2,
  via: ["vector", "keyword"],
});

const feed = (message: Message, ...events: ChatEvent[]) => events.reduce(applyEvent, message);

describe("applyEvent", () => {
  it("accumulates streamed text and clears the stage once sources arrive", () => {
    const message = feed(
      assistantMessage("a"),
      { type: "status", stage: "retrieve" },
      { type: "sources", items: [source(1)], query: null, timings: {} },
      { type: "delta", text: "防护等级是 " },
      { type: "delta", text: "IPX5 [[1]]。" },
    );

    expect(message.content).toBe("防护等级是 IPX5 [[1]]。");
    expect(message.stage).toBeNull();
    expect(message.searchQuery).toBeNull();
    expect(message.status).toBe("streaming");
    expect(feed(assistantMessage("a"), { type: "sources", items: [], query: "改写后的词", timings: {} }).searchQuery).toBe(
      "改写后的词",
    );
  });

  it("records the answer metadata on done", () => {
    const done: ChatEvent = {
      type: "done",
      mode: "llm",
      cited: [1],
      invalid_citations: [7],
      truncated: false,
      usage: { input_tokens: 120, output_tokens: 40 },
      latency_ms: 1500,
      first_token_ms: 600,
      model: "test",
    };

    const message = feed(assistantMessage("a"), done);

    expect(message.status).toBe("done");
    expect(message.meta).toMatchObject({ mode: "llm", cited: [1], invalid_citations: [7], first_token_ms: 600 });
  });

  it("turns a refusal into a refused message that keeps the nearest chunks", () => {
    const message = feed(assistantMessage("a"), { type: "refuse", message: "没有找到", nearest: [source(1), source(2)], latency_ms: 4 });

    expect(message.status).toBe("refused");
    expect(message.content).toBe("没有找到");
    expect(message.sources.map((item) => item.n)).toEqual([1, 2]);
  });

  it("keeps answering with extracted sentences after a degraded notice", () => {
    const message = feed(
      assistantMessage("a"),
      { type: "degraded", code: "upstream", message: "模型不可用。" },
      { type: "delta", text: "防护等级 IPX5。 [[1]]" },
    );

    expect(message.status).toBe("streaming");
    expect(message.content).toBe("防护等级 IPX5。 [[1]]");
    expect(message.notices).toEqual([{ tone: "warn", text: "模型不可用。" }]);
  });

  it("marks the message as failed on an error event without discarding the text", () => {
    const message = feed(
      assistantMessage("a"),
      { type: "delta", text: "已经输出的部分" },
      { type: "error", code: "interrupted", message: "模型在输出途中中断了。", partial: true },
    );

    expect(message.status).toBe("error");
    expect(message.content).toBe("已经输出的部分");
  });
});

describe("settle", () => {
  it("flags a stream that ended without a done event", () => {
    const message = settle(feed(assistantMessage("a"), { type: "delta", text: "半句" }), "interrupted");

    expect(message.status).toBe("error");
    expect(message.notices.at(-1)?.text).toContain("连接中断");
  });

  it("keeps partial text as stopped when the user pressed stop", () => {
    const message = settle(feed(assistantMessage("a"), { type: "delta", text: "半句" }), "stopped");

    expect(message.status).toBe("stopped");
    expect(message.content).toBe("半句");
  });

  it("does not touch a message that already finished", () => {
    const done = feed(assistantMessage("a"), { type: "refuse", message: "没有", nearest: [], latency_ms: 1 });

    expect(settle(done, "interrupted")).toBe(done);
  });
});

describe("toHistory", () => {
  it("keeps only completed turns and strips citation markers", () => {
    const answered = { ...feed(assistantMessage("a1"), { type: "delta", text: "IPX5 [[1]]。" }), status: "done" as const };
    const messages = [
      userMessage("u1", "耳机防水吗"),
      answered,
      userMessage("u2", "续航呢"),
      feed(assistantMessage("a2"), { type: "refuse", message: "没有", nearest: [], latency_ms: 1 }),
      userMessage("u3", "还在等"),
      assistantMessage("a3"),
    ];

    expect(toHistory(messages)).toEqual([
      { role: "user", content: "耳机防水吗" },
      { role: "assistant", content: "IPX5 。" },
    ]);
  });

  it("sends at most the last twelve turns", () => {
    const many = Array.from({ length: 10 }, (_, index) => [
      userMessage(`u${index}`, `问题${index}`),
      { ...assistantMessage(`a${index}`), status: "done" as const, content: `回答${index}` },
    ]).flat();

    expect(toHistory(many)).toHaveLength(12);
    expect(toHistory(many)[0]).toEqual({ role: "user", content: "问题4" });
  });
});

describe("splitAnswer", () => {
  it("turns markers into citation parts and flags numbers without a source", () => {
    expect(splitAnswer("见 [[1]]，另见 [[7]]。", 5)).toEqual([
      { kind: "text", text: "见 " },
      { kind: "citation", n: 1, valid: true },
      { kind: "text", text: "，另见 " },
      { kind: "citation", n: 7, valid: false },
      { kind: "text", text: "。" },
    ]);
  });

  it("hides a marker that is still arriving while streaming", () => {
    expect(splitAnswer("防护等级 IPX5 [", 5, true)).toEqual([{ kind: "text", text: "防护等级 IPX5 " }]);
    expect(splitAnswer("防护等级 IPX5 [", 5, false)).toEqual([{ kind: "text", text: "防护等级 IPX5 [" }]);
  });
});

describe("splitForHighlight", () => {
  it("maps code-point offsets onto UTF-16 indices", () => {
    const text = "甲😀乙丙";

    expect(toUtf16Index(text, 3)).toBe(4);
    expect(splitForHighlight(text, 1, 3)).toEqual({ before: "甲", highlight: "😀乙", after: "丙" });
  });
});
