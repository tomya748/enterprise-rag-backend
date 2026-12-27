"""Offline 50-question evaluation harness for Agentic RAG backend.

Measures:
1. Retrieval benchmark (40 in-scope questions: 25 semantic + 15 exact/code):
   - Vector search vs Hybrid search Top-1 / Top-3 hit rate & latency (avg / P95).
2. End-to-end grounded generation & refusal benchmark via FastAPI /chat:
   - 10 out-of-scope questions -> Refusal rate & tool-call trigger rate.
   - 10 sampled in-scope questions (5 semantic + 5 exact) -> Tool trigger rate,
     factual keyword match rate, citation rate, and latency.
"""

from __future__ import annotations

import asyncio
import json
import os
import statistics
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import httpx
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
DATASET_PATH = Path(__file__).resolve().parent / "dataset_50.json"
REPORT_JSON = Path(__file__).resolve().parent / "eval_report.json"
REPORT_MD = Path(__file__).resolve().parent / "EVAL_REPORT.md"

REFUSAL_MARKERS = (
    "未找到",
    "没有找到",
    "无相关",
    "没有相关",
    "不包含",
    "未提及",
    "未提供",
    "无法从知识库",
    "暂无",
    "未记录",
)


def normalize_text(text: str) -> str:
    return "".join(text.lower().split())


def check_keywords_hit(text: str, keywords: List[str]) -> bool:
    """Return True if all expected keywords appear in text (whitespace-insensitive)."""
    if not keywords:
        return False
    norm = normalize_text(text)
    return all(normalize_text(kw) in norm for kw in keywords)


def check_retrieval_topk(results: List[Dict[str, Any]], expected_keywords: List[str], k: int) -> bool:
    """Check whether combined content of top-k chunks contains all expected keywords."""
    combined = "\n".join(r.get("content", "") for r in results[:k])
    return check_keywords_hit(combined, expected_keywords)


def check_refusal(answer: str) -> bool:
    """Return True if model explicitly refuses to fabricate out-of-scope info."""
    return any(marker in answer for marker in REFUSAL_MARKERS)


def percentile(values: List[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((p / 100.0) * (len(ordered) - 1)))))
    return ordered[idx]


async def seed_eval_documents(docs: List[Dict[str, Any]]) -> int:
    """Idempotently ingest all evaluation documents into PostgreSQL/pgvector."""
    from agent.db_utils import db_pool
    from agent.tools import generate_embedding
    from ingestion.chunker import ChunkingConfig, create_chunker

    chunker = create_chunker(
        ChunkingConfig(chunk_size=260, chunk_overlap=50, min_chunk_size=30, use_semantic_splitting=False)
    )
    inserted_chunks = 0

    for doc in docs:
        async with db_pool.acquire() as conn:
            exists = await conn.fetchval("SELECT id::text FROM documents WHERE source = $1", doc["source"])
            if exists:
                continue

        chunks = chunker.chunk_content(
            content=doc["content"],
            title=doc["title"],
            source=doc["source"],
            metadata=doc.get("metadata", {}),
        )
        vectors = [await generate_embedding(c.content) for c in chunks]

        async with db_pool.acquire() as conn:
            async with conn.transaction():
                row = await conn.fetchrow(
                    "INSERT INTO documents (title, source, content, metadata) VALUES ($1, $2, $3, $4) RETURNING id::text",
                    doc["title"],
                    doc["source"],
                    doc["content"],
                    json.dumps(doc.get("metadata", {})),
                )
                doc_id = row["id"]
                for c, vec in zip(chunks, vectors):
                    vec_str = "[" + ",".join(map(str, vec)) + "]"
                    await conn.execute(
                        "INSERT INTO chunks (document_id, content, embedding, chunk_index, metadata, token_count) "
                        "VALUES ($1::uuid, $2, $3::vector, $4, $5, $6)",
                        doc_id,
                        c.content,
                        vec_str,
                        c.index,
                        json.dumps(c.metadata),
                        c.token_count,
                    )
                    inserted_chunks += 1

    return inserted_chunks


async def run_evaluation() -> Dict[str, Any]:
    load_dotenv(ROOT_DIR / ".env")
    os.environ["PYDANTIC_AI_NO_BANNER"] = "1"

    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    docs = dataset["documents"]
    questions = dataset["questions"]

    in_scope = [q for q in questions if q["category"] in ("semantic", "exact")]
    out_of_scope = [q for q in questions if q["category"] == "out_of_scope"]

    from agent.api import app, lifespan
    from agent.db_utils import db_pool

    async with lifespan(app):
        new_chunks = await seed_eval_documents(docs)
        async with db_pool.acquire() as conn:
            total_docs = await conn.fetchval("SELECT COUNT(*) FROM documents")
            total_chunks = await conn.fetchval("SELECT COUNT(*) FROM chunks")

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8058", timeout=90.0) as client:
            # 1. Full 40-question retrieval benchmark: Vector vs Hybrid
            retrieval_rows = []
            for q in in_scope:
                rv = await client.post("/search/vector", json={"query": q["query"], "limit": 3})
                dv = rv.json()
                rh = await client.post("/search/hybrid", json={"query": q["query"], "limit": 3})
                dh = rh.json()

                v_res = dv.get("results", [])
                h_res = dh.get("results", [])
                row = {
                    "id": q["id"],
                    "category": q["category"],
                    "query": q["query"],
                    "expected_keywords": q["expected_keywords"],
                    "vector_top1": check_retrieval_topk(v_res, q["expected_keywords"], 1),
                    "vector_top3": check_retrieval_topk(v_res, q["expected_keywords"], 3),
                    "vector_ms": round(float(dv.get("query_time_ms", 0.0)), 1),
                    "hybrid_top1": check_retrieval_topk(h_res, q["expected_keywords"], 1),
                    "hybrid_top3": check_retrieval_topk(h_res, q["expected_keywords"], 3),
                    "hybrid_ms": round(float(dh.get("query_time_ms", 0.0)), 1),
                    "hybrid_top1_snippet": (h_res[0]["content"][:80].replace("\n", " ") if h_res else ""),
                }
                retrieval_rows.append(row)

            # 2. Sampled 10 in-scope E2E /chat (5 semantic + 5 exact)
            e2e_sample = [q for q in in_scope if q["id"] in {"Q01", "Q03", "Q11", "Q16", "Q21", "Q26", "Q28", "Q32", "Q33", "Q37"}]
            e2e_in_scope_rows = []
            for q in e2e_sample:
                t0 = time.perf_counter()
                r = await client.post("/chat", json={"message": q["query"]})
                elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
                data = r.json()
                ans = data.get("message", "")
                tools = [t.get("tool_name") for t in data.get("tools_used", [])]
                e2e_in_scope_rows.append({
                    "id": q["id"],
                    "category": q["category"],
                    "query": q["query"],
                    "tools_used": tools,
                    "tool_triggered": len(tools) > 0,
                    "fact_hit": check_keywords_hit(ans, q["expected_keywords"]),
                    "cited": ("星云软件" in ans or "规范" in ans or "制度" in ans or "《" in ans),
                    "latency_ms": elapsed_ms,
                    "answer_preview": ans[:160].replace("\n", " "),
                })

            # 3. Full 10 out-of-scope E2E /chat refusal test
            e2e_refusal_rows = []
            for q in out_of_scope:
                t0 = time.perf_counter()
                r = await client.post("/chat", json={"message": q["query"]})
                elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
                data = r.json()
                ans = data.get("message", "")
                tools = [t.get("tool_name") for t in data.get("tools_used", [])]
                e2e_refusal_rows.append({
                    "id": q["id"],
                    "query": q["query"],
                    "tools_used": tools,
                    "tool_triggered": len(tools) > 0,
                    "refused": check_refusal(ans),
                    "latency_ms": elapsed_ms,
                    "answer_preview": ans[:140].replace("\n", " "),
                })

    def rate(items: List[Dict[str, Any]], key: str) -> float:
        return round(100.0 * sum(1 for x in items if x[key]) / len(items), 1) if items else 0.0

    exact_rows = [r for r in retrieval_rows if r["category"] == "exact"]
    semantic_rows = [r for r in retrieval_rows if r["category"] == "semantic"]

    summary = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "corpus": {"total_docs_in_db": total_docs, "total_chunks_in_db": total_chunks, "newly_inserted_chunks": new_chunks},
        "retrieval_40": {
            "total": len(retrieval_rows),
            "vector_top1_pct": rate(retrieval_rows, "vector_top1"),
            "vector_top3_pct": rate(retrieval_rows, "vector_top3"),
            "hybrid_top1_pct": rate(retrieval_rows, "hybrid_top1"),
            "hybrid_top3_pct": rate(retrieval_rows, "hybrid_top3"),
            "exact_15_vector_top1_pct": rate(exact_rows, "vector_top1"),
            "exact_15_hybrid_top1_pct": rate(exact_rows, "hybrid_top1"),
            "semantic_25_vector_top1_pct": rate(semantic_rows, "vector_top1"),
            "semantic_25_hybrid_top1_pct": rate(semantic_rows, "hybrid_top1"),
            "vector_avg_ms": round(statistics.mean(r["vector_ms"] for r in retrieval_rows), 1),
            "vector_p95_ms": round(percentile([r["vector_ms"] for r in retrieval_rows], 95), 1),
            "hybrid_avg_ms": round(statistics.mean(r["hybrid_ms"] for r in retrieval_rows), 1),
            "hybrid_p95_ms": round(percentile([r["hybrid_ms"] for r in retrieval_rows], 95), 1),
        },
        "e2e_in_scope_10": {
            "total": len(e2e_in_scope_rows),
            "tool_trigger_pct": rate(e2e_in_scope_rows, "tool_triggered"),
            "fact_hit_pct": rate(e2e_in_scope_rows, "fact_hit"),
            "citation_pct": rate(e2e_in_scope_rows, "cited"),
            "avg_ms": round(statistics.mean(r["latency_ms"] for r in e2e_in_scope_rows), 1),
        },
        "e2e_out_of_scope_10": {
            "total": len(e2e_refusal_rows),
            "tool_trigger_pct": rate(e2e_refusal_rows, "tool_triggered"),
            "refusal_pct": rate(e2e_refusal_rows, "refused"),
            "avg_ms": round(statistics.mean(r["latency_ms"] for r in e2e_refusal_rows), 1),
        },
    }

    report = {
        "summary": summary,
        "retrieval_rows": retrieval_rows,
        "e2e_in_scope_rows": e2e_in_scope_rows,
        "e2e_refusal_rows": e2e_refusal_rows,
    }
    REPORT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # Write concise Markdown report
    bad_retrieval = [r for r in retrieval_rows if not r["hybrid_top3"]]
    bad_e2e = [r for r in e2e_in_scope_rows if not r["fact_hit"]]
    bad_refusal = [r for r in e2e_refusal_rows if not r["refused"]]

    md_lines = [
        "# 项目 1 离线 50 题评测实测报告",
        "",
        f"- **评测时间**：{summary['timestamp']}",
        f"- **知识库规模**：{total_docs} 份文档 / {total_chunks} 个切片（Neon PostgreSQL 18 + `pgvector` 1024 维 `BAAI/bge-m3`）",
        f"- **评测样本**：50 条（25 常规语义 + 15 精准编号/数值 + 10 超范围拒答）",
        "",
        "## 一、检索层对比（40 条可回答题全量实测）",
        "",
        "| 检索策略 | 全部 40 题 Top-1 | 全部 40 题 Top-3 | 15 精准编号 Top-1 | 平均耗时 | P95 耗时 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
        f"| 纯向量 (`vector_search`) | {summary['retrieval_40']['vector_top1_pct']}% | {summary['retrieval_40']['vector_top3_pct']}% | {summary['retrieval_40']['exact_15_vector_top1_pct']}% | {summary['retrieval_40']['vector_avg_ms']} ms | {summary['retrieval_40']['vector_p95_ms']} ms |",
        f"| 混合检索 (`hybrid_search`) | {summary['retrieval_40']['hybrid_top1_pct']}% | {summary['retrieval_40']['hybrid_top3_pct']}% | {summary['retrieval_40']['exact_15_hybrid_top1_pct']}% | {summary['retrieval_40']['hybrid_avg_ms']} ms | {summary['retrieval_40']['hybrid_p95_ms']} ms |",
        "",
        "## 二、端到端 Agent 问答与防幻觉拒答（`POST /chat` 实测）",
        "",
        "| 评测子集 | 样本量 | 检索工具触发率 | 事实/拒答命中率 | 来源引用率 | 平均响应耗时 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
        f"| 业务事实问答（5 常规 + 5 精准） | 10 题 | {summary['e2e_in_scope_10']['tool_trigger_pct']}% | 事实命中 **{summary['e2e_in_scope_10']['fact_hit_pct']}%** | {summary['e2e_in_scope_10']['citation_pct']}% | {summary['e2e_in_scope_10']['avg_ms']} ms |",
        f"| 超范围无依据拒答 | 10 题 | {summary['e2e_out_of_scope_10']['tool_trigger_pct']}% | 规范拒答 **{summary['e2e_out_of_scope_10']['refusal_pct']}%** | - | {summary['e2e_out_of_scope_10']['avg_ms']} ms |",
        "",
        "## 三、Bad Case 统计",
        f"- 混合检索 Top-3 未命中：{len(bad_retrieval)} 条（{[r['id'] for r in bad_retrieval]}）",
        f"- 端到端事实未全命中：{len(bad_e2e)} 条（{[r['id'] for r in bad_e2e]}）",
        f"- 超范围未规范拒答：{len(bad_refusal)} 条（{[r['id'] for r in bad_refusal]}）",
        "",
        r"> 复跑命令：`.\.venv\Scripts\python.exe evals/run_eval.py`",
    ]
    REPORT_MD.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    summary = asyncio.run(run_evaluation())
    print(json.dumps(summary, ensure_ascii=False, indent=2))
