from __future__ import annotations

import argparse
import asyncio
import sys
import time
from pathlib import Path

from . import evaluation
from .chat import answer_stream
from .config import ROOT, Settings
from .deps import build_deps
from .embeddings import EmbeddingError, create_embedder
from .ingest import FileReport, IngestError, ingest_directory
from .store import Index, IndexEmpty, IndexMismatch

RESULTS_FILE = ROOT / "data" / "index" / "eval-results.jsonl"
STATUS_LABELS = {"added": "新增", "updated": "更新", "unchanged": "未变化", "failed": "失败"}


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        settings = Settings.from_env()
    except ValueError as exc:
        return _fail(f"配置错误：{exc}")
    handlers = {"ingest": _ingest, "status": _status, "eval": _eval, "ask": _ask}
    try:
        return handlers[args.command](settings, args)
    except (IngestError, EmbeddingError, IndexEmpty, IndexMismatch, OSError) as exc:
        return _fail(str(exc))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rag", description="多文档 RAG 助手：入库、评测、提问")
    commands = parser.add_subparsers(dest="command", required=True)

    ingest = commands.add_parser("ingest", help="解析并索引文档目录（PDF / Markdown / TXT）")
    ingest.add_argument("directory", nargs="?", help="默认是 data/docs")

    commands.add_parser("status", help="查看配置与索引状态")

    evaluate = commands.add_parser("eval", help="用固定问题集评测检索：hit-rate@5 与拒答正确率")
    evaluate.add_argument("--questions", help="问题集 JSONL 路径，默认 eval/questions.jsonl")
    evaluate.add_argument("--min-hit-rate", type=float, default=evaluation.DEFAULT_MIN_HIT_RATE)
    evaluate.add_argument("--min-refusal", type=float, default=1.0)

    ask = commands.add_parser("ask", help="在命令行问一个问题")
    ask.add_argument("question")
    return parser


def _ingest(settings: Settings, args) -> int:
    embedder = create_embedder(settings)
    directory = Path(args.directory) if args.directory else None
    report = ingest_directory(Index(settings.index_path), embedder, settings, directory)

    if report.rebuilt:
        print("embedding 模型或切分参数变了，已整体重建索引。\n")
    for entry in report.files:
        print(_file_line(entry))
    for path in report.removed:
        print(f"移除  {path}（文件已不在文档目录里）")
    print(
        f"\n共 {len(report.files)} 个文件：新增 {report.count('added')} · 更新 {report.count('updated')}"
        f" · 未变化 {report.count('unchanged')} · 移除 {len(report.removed)} · 失败 {len(report.failed())}"
    )
    print(f"chunk 总数 {report.total_chunks}，本次 embedding 约 {report.embedding_tokens} 个 token，耗时 {report.seconds:.1f}s")
    return 1 if report.failed() else 0


def _file_line(entry: FileReport) -> str:
    label = STATUS_LABELS[entry.status]
    if entry.status == "failed":
        return f"{label}  {entry.rel_path}\n      └ {entry.error}"
    if entry.status == "unchanged":
        return f"{label}  {entry.rel_path}  {entry.pages} 页 / {entry.chunks} 个 chunk"
    return f"{label}  {entry.rel_path}  {entry.pages} 页 / {entry.chunks} 个 chunk / {entry.seconds:.1f}s"


def _status(settings: Settings, args) -> int:
    index = Index(settings.index_path)
    meta = index.meta()
    print(f"回答模式：{'模型生成' if settings.uses_llm else '离线片段摘录'}（RAG_ANSWER_MODE={settings.answer_mode}）")
    print(f"模型：{settings.llm_model if settings.uses_llm else '-'}   embedding：{settings.embeddings}")
    if not meta:
        print("索引：空的，请先运行 make ingest")
        return 0
    documents, chunks = index.counts()
    print(f"索引：{meta.get('embedder_name')} · {documents} 个文档 · {chunks} 个 chunk")
    print(
        f"切分：目标 {meta.get('chunk_target_tokens')} / 上限 {meta.get('chunk_max_tokens')} token，"
        f"重叠 {float(meta.get('chunk_overlap', 0)):.0%}；解析器版本 {meta.get('parser_version')}"
    )
    for row in index.documents():
        print(f"  {row.rel_path}  {row.page_count} 页  {row.chunk_count} 个 chunk  《{row.title}》")
    return 0


def _eval(settings: Settings, args) -> int:
    questions = Path(args.questions) if args.questions else evaluation.QUESTIONS_FILE
    cases = evaluation.load_cases(questions)
    results, summary, seconds = asyncio.run(_run_eval(settings, cases))
    print(evaluation.format_report(results, summary, args.min_hit_rate, args.min_refusal, seconds))
    evaluation.write_results(RESULTS_FILE, results)
    print(f"每条明细已写入 {RESULTS_FILE.relative_to(ROOT)}")
    return 0 if evaluation.passed(summary, args.min_hit_rate, args.min_refusal) else 1


async def _run_eval(settings: Settings, cases: list[evaluation.EvalCase]):
    deps = await build_deps(settings, Index(settings.index_path))
    if deps.retriever is None:
        raise IngestError("embedding 模型没有加载成功：" + "；".join(problem.message for problem in deps.problems))
    started = time.perf_counter()
    results = await evaluation.run_eval(deps, cases)
    return results, evaluation.summarize(results), time.perf_counter() - started


def _ask(settings: Settings, args) -> int:
    events = asyncio.run(_ask_events(args.question, settings))
    return 0 if _print_answer(events) else 1


async def _ask_events(question: str, settings: Settings) -> list[dict]:
    deps = await build_deps(settings, Index(settings.index_path))
    if deps.retriever is None:
        raise IngestError("embedding 模型没有加载成功：" + "；".join(problem.message for problem in deps.problems))
    return [item async for item in answer_stream(question, [], deps)]


def _print_answer(events: list[dict]) -> bool:
    failed = False
    for item in events:
        kind = item["type"]
        if kind == "sources":
            print("来源：")
            for source in item["items"]:
                where = f"第 {source['page']} 页" if source["page"] is not None else "无分页"
                print(f"  [{source['n']}] 《{source['title']}》{where} · 相似度 {source['similarity']:.2f}")
            print()
        elif kind == "delta":
            print(item["text"], end="", flush=True)
        elif kind in {"refuse", "degraded", "error"}:
            failed = kind == "error"
            print(f"\n[{kind}] {item['message']}")
            for source in item.get("nearest", []):
                print(f"  最接近 [{source['n']}] 《{source['title']}》 {source['snippet']}")
        elif kind == "done":
            print(f"\n\n（模式 {item['mode']}，首个 token {item['first_token_ms']} ms，总耗时 {item['latency_ms']} ms，引用 {item['cited']}）")
    return not failed


def _fail(message: str) -> int:
    print(f"\n出错：{message}", file=sys.stderr)
    return 1
