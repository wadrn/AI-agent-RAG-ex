import { useCallback, useRef, useState } from "react";
import { ApiError, streamChat } from "../api/client";
import { assistantMessage, applyEvent, settle, toHistory, userMessage, type Message } from "../lib/chatState";
import { readNdjson } from "../lib/ndjson";
import type { ChatEvent } from "../api/types";

const BACKEND_DOWN = "无法连接后端服务，请确认已经运行 make dev。";

export function useChat() {
  const [messages, setMessages] = useState<Message[]>([]);
  const [streaming, setStreaming] = useState(false);
  const state = useRef<Message[]>([]);
  const inFlight = useRef<AbortController | null>(null);

  const commit = useCallback((update: (previous: Message[]) => Message[]) => {
    state.current = update(state.current);
    setMessages(state.current);
  }, []);

  const send = useCallback(
    async (text: string) => {
      const question = text.trim();
      // One request at a time: clicking or pressing Enter again while streaming sends nothing.
      if (!question || inFlight.current) return;
      const controller = new AbortController();
      const replyId = crypto.randomUUID();
      const history = toHistory(state.current);
      inFlight.current = controller;
      setStreaming(true);
      commit((previous) => [...previous, userMessage(crypto.randomUUID(), question), assistantMessage(replyId)]);

      const update = (change: (message: Message) => Message) =>
        commit((previous) => previous.map((message) => (message.id === replyId ? change(message) : message)));

      try {
        const response = await streamChat(question, history, controller.signal);
        if (!response.body) throw new Error("后端没有返回响应体");
        for await (const event of readNdjson<ChatEvent>(response.body)) {
          update((message) => applyEvent(message, event));
        }
        update((message) => settle(message, "interrupted"));
      } catch (error) {
        if (controller.signal.aborted) {
          update((message) => settle(message, "stopped"));
        } else {
          const detail = error instanceof ApiError ? error.message : error instanceof TypeError ? BACKEND_DOWN : undefined;
          update((message) => settle(message, "failed", detail));
        }
      } finally {
        inFlight.current = null;
        setStreaming(false);
      }
    },
    [commit],
  );

  const stop = useCallback(() => inFlight.current?.abort(), []);

  const reset = useCallback(() => {
    stop();
    commit(() => []);
  }, [commit, stop]);

  return { messages, streaming, send, stop, reset };
}
