from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .config import ROOT
from .deps import Deps
from .retrieval import SearchResult

QUESTIONS_FILE = ROOT / "eval" / "questions.jsonl"
DEFAULT_MIN_HIT_RATE = 0.85
VERDICTS = {True: "通过", False: "失败", None: "交模型"}


@dataclass(frozen=True)
class EvalCase:
    id: str
    question: str
    expect_doc: str = ""
    keywords: tuple[str, ...] = ()
    should_refuse: bool = False
    judge: str = "retrieval"  # retrieval: the retrieval layer must refuse; model: a refusal is left to the answer step


@dataclass
class CaseResult:
    case: EvalCase
    passed: bool | None  # None: not decidable at the retrieval layer
    reason: str
    top_similarity: float
    threshold: float
    refused: bool
    recalled: list[tuple[str, int | None, float]]  # (document title, page, vector similarity)


def load_cases(path: Path) -> list[EvalCase]:
    cases = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("//"):
            continue
        item = json.loads(line)
        cases.append(
            EvalCase(
                id=str(item["id"]),
                question=item["question"],
                expect_doc=item.get("expect_doc", ""),
                keywords=tuple(item.get("keywords", ())),
                should_refuse=bool(item.get("should_refuse", False)),
                judge=item.get("judge", "retrieval"),
            )
        )
    return cases


async def run_eval(deps: Deps, cases: list[EvalCase]) -> list[CaseResult]:
    results = []
    for case in cases:
        results.append(judge(case, await deps.retriever.search(case.question)))
    return results


def judge(case: EvalCase, search: SearchResult) -> CaseResult:
    """A positive passes when the expected document is in the top 5 with all its keywords; a negative passes when refused."""
    hits = search.hits[:5]
    top = max((hit.similarity for hit in hits), default=0.0)
    observed = dict(
        top_similarity=top,
        threshold=search.threshold,
        refused=search.refused,
        recalled=[(hit.row.doc_title, hit.row.page_no, hit.similarity) for hit in hits],
    )
    if case.should_refuse:
        if search.refused:
            return CaseResult(case, True, "", **observed)
        if case.judge == "model":
            reason = f"检索层没有拒答（最高相似度 {top:.2f}），是否拒答由模型在生成时判断"
            return CaseResult(case, None, reason, **observed)
        reason = f"应该拒答，却召回了内容（最高相似度 {top:.2f}，阈值 {search.threshold:.2f}）"
        return CaseResult(case, False, reason, **observed)
    if search.refused:
        reason = f"不该拒答却拒答了（最高相似度 {top:.2f} < 阈值 {search.threshold:.2f}）"
        return CaseResult(case, False, reason, **observed)
    matching = [hit for hit in hits if _is_expected(hit.row.rel_path, case.expect_doc)]
    if not matching:
        found = "、".join(dict.fromkeys(title for title, _, _ in observed["recalled"])) or "无"
        return CaseResult(case, False, f"前 5 条里没有目标文档，实际召回了：{found}", **observed)
    text = "".join(hit.row.text for hit in matching).lower()
    missing = [keyword for keyword in case.keywords if keyword.lower() not in text]
    if missing:
        return CaseResult(case, False, f"召回了目标文档，但片段里缺少：{'、'.join(missing)}", **observed)
    return CaseResult(case, True, "", **observed)


def summarize(results: list[CaseResult]) -> dict[str, float]:
    positives = [result for result in results if not result.case.should_refuse]
    negatives = [result for result in results if result.case.should_refuse and result.case.judge == "retrieval"]
    deferred = [result for result in results if result.case.judge == "model"]
    return {
        "positives": len(positives),
        "negatives": len(negatives),
        "deferred": len(deferred),
        "deferred_refused": sum(result.refused for result in deferred),
        "hit_rate": sum(result.passed is True for result in positives) / len(positives) if positives else 0.0,
        "refusal_accuracy": sum(result.passed is True for result in negatives) / len(negatives) if negatives else 0.0,
    }


def passed(summary: dict[str, float], min_hit_rate: float, min_refusal: float) -> bool:
    return summary["hit_rate"] >= min_hit_rate and summary["refusal_accuracy"] >= min_refusal


def format_report(
    results: list[CaseResult], summary: dict[str, float], min_hit_rate: float, min_refusal: float, seconds: float
) -> str:
    lines = [f"{'编号':<5} {'结果':<5} {'相似度/阈值':<12} 问题"]
    for result in results:
        score = f"{result.top_similarity:>5.2f}/{result.threshold:<5.2f}"
        lines.append(f"{result.case.id:<5} {VERDICTS[result.passed]:<5} {score} {result.case.question}")
        if result.reason:
            lines.append(f"           └ {result.reason}")
        lines.append("           召回：" + "；".join(_where(title, page) for title, page, _ in result.recalled[:3]))
    lines += [
        "",
        f"hit-rate@5    {summary['hit_rate']:.2f}（正例 {summary['positives']} 条，要求 ≥ {min_hit_rate:.2f}）",
        f"拒答正确率    {summary['refusal_accuracy']:.2f}（检索层负例 {summary['negatives']} 条，要求 ≥ {min_refusal:.2f}）",
    ]
    if summary["deferred"]:
        lines.append(
            f"交模型判断    {summary['deferred']} 条话题沾边的负例，检索层拒答了其中 {summary['deferred_refused']} 条"
        )
    lines.append(f"耗时 {seconds:.1f}s")
    return "\n".join(lines)


def write_results(path: Path, results: list[CaseResult]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for result in results:
            handle.write(
                json.dumps(
                    {
                        "id": result.case.id,
                        "question": result.case.question,
                        "passed": result.passed,
                        "reason": result.reason,
                        "top_similarity": round(result.top_similarity, 4),
                        "threshold": result.threshold,
                        "refused": result.refused,
                        "recalled": [
                            {"title": title, "page": page, "similarity": round(score, 4)}
                            for title, page, score in result.recalled
                        ],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )


def _is_expected(rel_path: str, expect_doc: str) -> bool:
    return not expect_doc or rel_path == expect_doc or Path(rel_path).name == expect_doc


def _where(title: str, page: int | None) -> str:
    return f"{title}（第 {page} 页）" if page is not None else title
