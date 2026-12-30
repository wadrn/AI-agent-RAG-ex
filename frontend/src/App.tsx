import { useEffect, useRef, useState } from "react";
import { fetchHealth } from "./api/client";
import type { Health, SourceItem } from "./api/types";
import { ChatMessage } from "./components/ChatMessage";
import { Composer } from "./components/Composer";
import { DocViewer } from "./components/DocViewer";
import { EmptyState } from "./components/EmptyState";
import { Header } from "./components/Header";
import { SourceList } from "./components/SourceList";
import { useChat } from "./hooks/useChat";

const HEALTH_INTERVAL_MS = 15000;
const NEAR_BOTTOM_PX = 120;
const NARROW_SCREEN_PX = 1024;

export default function App() {
  const { messages, streaming, send, stop, reset } = useChat();
  const [health, setHealth] = useState<Health | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);
  const [openSource, setOpenSource] = useState<SourceItem | null>(null);
  const scrollRef = useRef<HTMLDivElement>(null);
  const sideRef = useRef<HTMLElement>(null);
  const stickToBottom = useRef(true);

  useEffect(() => {
    let stale = false;
    const controller = new AbortController();
    const load = () =>
      fetchHealth(controller.signal)
        .then((result) => {
          if (!stale) {
            setHealth(result);
            setHealthError(null);
          }
        })
        .catch(() => {
          if (!stale) setHealthError("连不上后端（8000 端口）");
        });
    load();
    const timer = window.setInterval(load, HEALTH_INTERVAL_MS);
    return () => {
      stale = true;
      controller.abort();
      window.clearInterval(timer);
    };
  }, []);

  useEffect(() => {
    if (stickToBottom.current) {
      const element = scrollRef.current;
      if (element) element.scrollTop = element.scrollHeight;
    }
  }, [messages]);

  const ask = (text: string) => {
    stickToBottom.current = true;
    setOpenSource(null);
    send(text);
  };

  // On a phone the sources and the document sit below the chat, so bring them into view when opened.
  const open = (source: SourceItem) => {
    setOpenSource(source);
    if (window.innerWidth < NARROW_SCREEN_PX) {
      window.setTimeout(() => sideRef.current?.scrollIntoView({ behavior: "smooth", block: "start" }), 0);
    }
  };

  // A refusal lists its nearest chunks inline, so only real answers feed the sources panel.
  const answered = [...messages]
    .reverse()
    .find((message) => message.role === "assistant" && message.status === "done" && message.sources.length > 0);

  return (
    <div className="app">
      <Header health={health} error={healthError} onReset={reset} canReset={messages.length > 0} />
      {health?.problems.map((problem, index) => (
        <div key={index} className="banner banner--bad">
          {problem.message}
        </div>
      ))}
      {health?.next_step && <div className="banner">{health.next_step}</div>}

      <main className="layout">
        <section className="chat">
          <div
            className="chat__scroll"
            ref={scrollRef}
            onScroll={(event) => {
              const element = event.currentTarget;
              stickToBottom.current = element.scrollHeight - element.scrollTop - element.clientHeight < NEAR_BOTTOM_PX;
            }}
          >
            {messages.length === 0 ? (
              <EmptyState onPick={ask} />
            ) : (
              messages.map((message) => (
                <ChatMessage
                  key={message.id}
                  message={message}
                  activeChunk={openSource?.chunk_id ?? null}
                  onPick={open}
                />
              ))
            )}
          </div>
          <Composer streaming={streaming} onSend={ask} onStop={stop} />
        </section>

        <aside className="side" ref={sideRef}>
          {openSource ? (
            <DocViewer key={openSource.chunk_id} source={openSource} onBack={() => setOpenSource(null)} />
          ) : (
            <section className="panel">
              <h2 className="panel__title">来源{answered ? `（${answered.sources.length}）` : ""}</h2>
              {answered?.searchQuery && <p className="panel__query">追问已改写为检索词：{answered.searchQuery}</p>}
              {answered ? (
                <SourceList sources={answered.sources} activeChunk={null} onPick={open} />
              ) : (
                <p className="panel__empty">
                  回答里的引用会列在这里。点回答中的引用标记或这里的卡片，可以在原文中看到被引用的片段。
                </p>
              )}
            </section>
          )}
        </aside>
      </main>
    </div>
  );
}
