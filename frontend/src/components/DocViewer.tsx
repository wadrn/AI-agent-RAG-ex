import { useEffect, useRef, useState } from "react";
import { fetchPage } from "../api/client";
import type { PageResponse, SourceItem } from "../api/types";
import { splitForHighlight } from "../lib/text";

/** Shows one page of the source document with the cited range highlighted. */
export function DocViewer({ source, onBack }: { source: SourceItem; onBack: () => void }) {
  const [ordinal, setOrdinal] = useState(source.page_ordinal);
  const [page, setPage] = useState<PageResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const markRef = useRef<HTMLElement>(null);

  useEffect(() => {
    let stale = false;
    const controller = new AbortController();
    setPage(null);
    setError(null);
    fetchPage(source.doc_id, ordinal, controller.signal)
      .then((result) => {
        if (!stale) setPage(result);
      })
      .catch((cause: unknown) => {
        if (!stale) setError(cause instanceof Error ? cause.message : "页面加载失败");
      });
    return () => {
      stale = true;
      controller.abort();
    };
  }, [source.doc_id, ordinal]);

  useEffect(() => {
    markRef.current?.scrollIntoView({ block: "center" });
  }, [page]);

  const citedHere = page !== null && ordinal === source.page_ordinal;
  const parts = page && citedHere ? splitForHighlight(page.text, source.start, source.end) : null;

  return (
    <section className="viewer">
      <header className="viewer__head">
        <button type="button" className="btn btn--ghost" onClick={onBack}>
          ← 返回来源
        </button>
        <div className="viewer__title">
          <strong>{page?.title ?? source.title}</strong>
          {page && page.page_count > 1 ? (
            <span className="viewer__pager">
              <button
                type="button"
                className="btn btn--ghost"
                disabled={ordinal === 0}
                onClick={() => setOrdinal(ordinal - 1)}
              >
                上一页
              </button>
              <span>
                第 {ordinal + 1} / {page.page_count} 页
              </span>
              <button
                type="button"
                className="btn btn--ghost"
                disabled={ordinal >= page.page_count - 1}
                onClick={() => setOrdinal(ordinal + 1)}
              >
                下一页
              </button>
            </span>
          ) : (
            <span className="viewer__pager">不分页</span>
          )}
        </div>
      </header>
      {source.section.length > 0 && <p className="viewer__path">{source.section.join(" › ")}</p>}
      {error && <p className="notice notice--error">{error}</p>}
      {page && (
        <>
          <pre className="viewer__text">
            {parts ? (
              <>
                {parts.before}
                <mark ref={markRef}>{parts.highlight}</mark>
                {parts.after}
              </>
            ) : (
              page.text
            )}
          </pre>
          <p className="viewer__note">
            {citedHere
              ? "高亮的就是回答引用的片段。页码和位置由后端从原文计算，不是模型给的。"
              : "这一页没有引用片段，可以翻到其他页查看。"}
          </p>
        </>
      )}
      {!page && !error && <p className="viewer__note">正在加载…</p>}
    </section>
  );
}
