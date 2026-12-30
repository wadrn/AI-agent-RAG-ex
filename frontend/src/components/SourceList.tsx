import type { SourceItem } from "../api/types";

export function SourceList({
  sources,
  activeChunk,
  onPick,
}: {
  sources: SourceItem[];
  activeChunk: number | null;
  onPick: (source: SourceItem) => void;
}) {
  return (
    <ol className="sources">
      {sources.map((source) => {
        const width = `${Math.round(Math.max(0, Math.min(1, source.similarity)) * 100)}%`;
        return (
          <li key={source.chunk_id}>
            <button
              type="button"
              className={`source ${activeChunk === source.chunk_id ? "source--active" : ""}`}
              onClick={() => onPick(source)}
              title="在原文中查看这段引用"
            >
              <span className="source__n">[{source.n}]</span>
              <span className="source__body">
                <span className="source__head">
                  <span className="source__title">{source.title}</span>
                  {source.page !== null && <span className="source__page">第 {source.page} 页</span>}
                </span>
                {source.section.length > 0 && <span className="source__path">{source.section.join(" › ")}</span>}
                <span className="source__snippet">{source.snippet}</span>
                <span className="source__facts">
                  <span className="meter" aria-hidden="true">
                    <span className="meter__fill" style={{ width }} />
                  </span>
                  <span>相似度 {source.similarity.toFixed(2)}</span>
                  {source.via.includes("vector") && <span className="tag">向量</span>}
                  {source.via.includes("keyword") && <span className="tag">关键词</span>}
                </span>
              </span>
            </button>
          </li>
        );
      })}
    </ol>
  );
}
