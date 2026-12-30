import type { ChatEvent, DoneMeta, SourceItem, Turn } from "../api/types";

export type MessageStatus = "streaming" | "done" | "refused" | "stopped" | "error";

export interface Notice {
  tone: "warn" | "error";
  text: string;
}

export interface Message {
  id: string;
  role: "user" | "assistant";
  content: string;
  status: MessageStatus;
  sources: SourceItem[];
  notices: Notice[];
  stage: string | null;
  searchQuery: string | null;
  meta: DoneMeta | null;
}

const MARKER = /\[\[\d{1,3}\]\]/g;

export function userMessage(id: string, content: string): Message {
  return { id, role: "user", content, status: "done", sources: [], notices: [], stage: null, searchQuery: null, meta: null };
}

export function assistantMessage(id: string): Message {
  return { id, role: "assistant", content: "", status: "streaming", sources: [], notices: [], stage: "retrieve", searchQuery: null, meta: null };
}

/** Only completed turns go back as history, without citation markers: the model cannot see the sources they point at. */
export function toHistory(messages: Message[], maxTurns = 12): Turn[] {
  const turns: Turn[] = [];
  for (let index = 0; index < messages.length; index += 1) {
    const current = messages[index];
    const reply = messages[index + 1];
    if (current?.role === "user" && reply?.role === "assistant" && reply.status === "done") {
      turns.push(
        { role: "user", content: current.content },
        { role: "assistant", content: reply.content.replace(MARKER, "") },
      );
    }
  }
  return turns.slice(-maxTurns);
}

export function applyEvent(message: Message, event: ChatEvent): Message {
  switch (event.type) {
    case "status":
      return { ...message, stage: event.stage };
    case "sources":
      return { ...message, sources: event.items, searchQuery: event.query, stage: null };
    case "delta":
      return { ...message, content: message.content + event.text };
    case "degraded":
      return withNotice(message, { tone: "warn", text: event.message });
    case "refuse":
      return { ...message, status: "refused", content: event.message, sources: event.nearest, stage: null };
    case "error":
      return withNotice(message, { tone: "error", text: event.message }, "error");
    case "done":
      return {
        ...message,
        status: "done",
        stage: null,
        meta: {
          mode: event.mode,
          cited: event.cited,
          invalid_citations: event.invalid_citations,
          truncated: event.truncated,
          usage: event.usage,
          latency_ms: event.latency_ms,
          first_token_ms: event.first_token_ms,
          model: event.model,
        },
      };
  }
}

/** How an unfinished message ends when the stream stops without a `done` event. */
export function settle(message: Message, outcome: "interrupted" | "stopped" | "failed", detail?: string): Message {
  if (message.status !== "streaming") return message;
  if (outcome === "stopped") {
    const text = message.content ? "已停止，以上内容不完整。" : "已停止。";
    return withNotice(message, { tone: "warn", text }, message.content ? "stopped" : "error");
  }
  const text =
    outcome === "interrupted" ? "连接中断了，答案可能不完整。" : (detail ?? "出了点问题，请稍后重试。");
  return withNotice(message, { tone: "error", text }, "error");
}

function withNotice(message: Message, notice: Notice, status: MessageStatus = message.status): Message {
  return { ...message, status, stage: null, notices: [...message.notices, notice] };
}
