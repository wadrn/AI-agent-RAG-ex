const EXAMPLES = [
  "X3 耳机的防护等级是多少？",
  "青云 X300 的电池容量是多少？",
  "生鲜食品签收后多久内可以退货？",
  "P1 项目的检索命中率要求达到多少？",
];

const REFUSAL_EXAMPLE = "帮我写一首关于秋天的诗";

export function EmptyState({ onPick }: { onPick: (question: string) => void }) {
  return (
    <div className="empty">
      <h2>问点什么试试</h2>
      <p>
        回答只依据知识库里的文档。每个结论后面的标记指向它引用的片段，点开可以在原文里看到高亮。
        知识库里没有答案的问题，它会直接说没有。
      </p>
      <ul className="empty__list">
        {EXAMPLES.map((question) => (
          <li key={question}>
            <button type="button" className="example" onClick={() => onPick(question)}>
              {question}
            </button>
          </li>
        ))}
        <li>
          <button type="button" className="example example--negative" onClick={() => onPick(REFUSAL_EXAMPLE)}>
            {REFUSAL_EXAMPLE} <span>（试试拒答）</span>
          </button>
        </li>
      </ul>
    </div>
  );
}
