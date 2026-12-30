import type { SourceItem } from "../api/types";
import type { Message } from "../lib/chatState";
import { splitAnswer, STAGE_LABELS } from "../lib/answer";
import { SourceList } from "./SourceList";

const MODE_TEXT: Record<string, string> = {
  llm: "模型生成",
  offline: "片段摘录",
  degraded: "已降级为片段摘录",
};

export function ChatMessage({
  message,
  activeChunk,
  onPick,
}: {
  message: Message;
  activeChunk: number | null;
  onPick: (source: SourceItem) => void;
}) {
  if (message.role === "user") {
    return (
      <article className="msg msg--user">
        <div className="bubble bubble--user">{message.content}</div>
      </article>
    );
  }

  const streaming = message.status === "streaming";
  const parts = splitAnswer(message.content, message.sources.length, streaming);
  const sourceAt = (n: number) => message.sources.find((source) => source.n === n);
  const isOpen = (n: number) => activeChunk !== null && sourceAt(n)?.chunk_id === activeChunk;

  return (
    <article className="msg msg--assistant">
      <div className="bubble bubble--assistant">
        {streaming && !message.content && (
          <p className="msg__stage">
            <span className="spinner" aria-hidden="true" />
            {STAGE_LABELS[message.stage ?? "retrieve"] ?? "思考中…"}
          </p>
        )}
        {message.status === "refused" ? (
          <div className="msg__refused">
            <strong>知识库里没有找到答案</strong>
            <p>{message.content}</p>
          </div>
        ) : (
          parts.length > 0 && (
            <div className="msg__answer">
              {parts.map((part, index) =>
                part.kind === "text" ? (
                  <span key={index}>{part.text}</span>
                ) : (
                  <button
                    key={index}
                    type="button"
                    className={`cite ${part.valid ? "" : "cite--invalid"} ${isOpen(part.n) ? "cite--active" : ""}`}
                    title={part.valid ? "查看引用的原文片段" : "模型引用了一个不存在的来源"}
                    onClick={() => {
                      const source = sourceAt(part.n);
                      if (source) onPick(source);
                    }}
                  >
                    {part.n}
                  </button>
                ),
              )}
              {streaming && <span className="caret" aria-hidden="true" />}
            </div>
          )
        )}
        {message.notices.map((notice, index) => (
          <p key={index} className={`notice notice--${notice.tone}`}>
            {notice.text}
          </p>
        ))}
      </div>
      <Meta message={message} />
      {message.status === "refused" && message.sources.length > 0 && (
        <div className="msg__nearest">
          <p className="msg__nearest-title">最接近的片段</p>
          <SourceList sources={message.sources} activeChunk={activeChunk} onPick={onPick} />
        </div>
      )}
    </article>
  );
}

function duration(ms: number): string {
  return ms < 1000 ? `${ms} ms` : `${(ms / 1000).toFixed(2)} s`;
}

function Meta({ message }: { message: Message }) {
  const meta = message.meta;
  if (!meta) return null;
  const usedTokens = meta.usage.input_tokens + meta.usage.output_tokens;
  const items = [
    MODE_TEXT[meta.mode] ?? meta.mode,
    meta.first_token_ms !== null ? `首字 ${duration(meta.first_token_ms)}` : null,
    `总耗时 ${duration(meta.latency_ms)}`,
    usedTokens ? `${meta.usage.input_tokens} 入 / ${meta.usage.output_tokens} 出 tokens` : null,
    meta.cited.length ? `引用 ${meta.cited.length} 处` : "未引用来源",
  ].filter((item): item is string => item !== null);
  const warnings = [
    meta.invalid_citations.length ? `${meta.invalid_citations.length} 个引用编号不存在，已标红` : null,
    meta.truncated ? "回答达到长度上限，可能不完整" : null,
  ].filter((item): item is string => item !== null);

  return (
    <div className="meta">
      {items.map((item) => (
        <span key={item} className="meta__item">
          {item}
        </span>
      ))}
      {warnings.map((item) => (
        <span key={item} className="meta__item meta__item--bad">
          {item}
        </span>
      ))}
    </div>
  );
}
