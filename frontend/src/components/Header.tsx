import type { Health } from "../api/types";

const MODE_LABELS: Record<Health["answer_mode"], string> = {
  llm: "模型生成",
  offline: "离线 · 片段摘录",
  degraded: "已降级",
};

export function Header({ health, error, onReset, canReset }: {
  health: Health | null;
  error: string | null;
  onReset: () => void;
  canReset: boolean;
}) {
  return (
    <header className="header">
      <div className="header__brand">
        <h1>文档问答助手</h1>
        <p className="header__sub">多文档 RAG · 流式回答 · 引用可溯源</p>
      </div>
      <div className="header__facts">
        {error && <span className="badge badge--bad">{error}</span>}
        {health && (
          <span className={`badge ${health.answer_mode === "llm" ? "badge--ok" : "badge--muted"}`}>
            {MODE_LABELS[health.answer_mode]}
            {health.model ? ` · ${health.model}` : ""}
          </span>
        )}
        {health && (
          <span className="badge badge--muted">
            {health.documents} 个文档 · {health.chunks} 个片段
          </span>
        )}
        {canReset && (
          <button type="button" className="btn btn--ghost" onClick={onReset}>
            新对话
          </button>
        )}
      </div>
    </header>
  );
}
