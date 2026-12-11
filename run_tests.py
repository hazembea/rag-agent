"""
Comprehensive test script for the RAG Agent.
1. Indexes all 4 sample docs into ChromaDB.
2. Runs retrieval evaluation (recall@5) against test_cases.json.
3. Runs full agent.answer() (LLM + citations) for a battery of questions.
No network needed for steps 1-2; step 3 calls NVIDIA NIM (reachable).
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

from src.agent.graph import RAGAgent
from src.config import settings
from src.documents.chunking import Chunker
from src.documents.loader import DocumentLoader
from src.eval.harness import EvalHarness
from src.vectorstore.store import VectorStore


SAMPLE_DIR = Path("./data/sample_docs")
TEST_CASES_PATH = Path("./src/eval/test_cases.json")


def index_sample_docs(vs: VectorStore) -> int:
    """Load + chunk + index all sample docs. Returns total chunks added."""
    vs.reset()
    loader = DocumentLoader(data_dir=str(SAMPLE_DIR))
    docs = loader.load()
    print(f"[INDEX] Loaded {len(docs)} documents from {SAMPLE_DIR}")
    for d in docs:
        m = d.metadata or {}
        print(f"   - {m.get('file_name')} ({m.get('file_type')})")

    chunker = Chunker(chunk_size=512, chunk_overlap=50)
    nodes = chunker.chunk(docs)
    print(f"[INDEX] Created {len(nodes)} chunks")

    vs.insert_nodes(nodes)
    print(f"[INDEX] Inserted. Collection count now: {vs.get_collection_count()}")
    return len(nodes)


def run_retrieval_eval(agent: RAGAgent):
    """Run the recall@5 evaluation harness."""
    with open(TEST_CASES_PATH, "r", encoding="utf-8") as f:
        test_cases = json.load(f)

    harness = EvalHarness(agent, recall_at=settings.eval_recall_at)
    results = harness.run_all(test_cases)
    summary = harness.summary(results)

    print("\n" + "=" * 60)
    print("RETRIEVAL EVALUATION (recall@5)")
    print("=" * 60)
    for r in results:
        status = "HIT" if r.hit else "MISS"
        print(f"  [{status}] Q{r.question[:45]:45s} expected={r.expected_source:30s} "
              f"rank={r.rank} retrieved={r.retrieved_sources}")
    print("-" * 60)
    for k, v in summary.items():
        print(f"  {k}: {v}")
    print("=" * 60)
    return summary


async def run_agent_qa(agent: RAGAgent):
    """Run full RAG Q&A (retrieval + LLM answer + citations)."""
    questions = [
        # company_policy.txt
        "What is the return window for unused items?",
        "Can defective items be returned, and within how many days?",
        "How long do PayPal refunds take to appear?",
        "Which items are excluded from returns?",
        "What is the customer support phone number?",
        # test_hr_policy.txt
        "How many days of paid annual leave do full-time employees get?",
        "What is the maternity leave policy?",
        "What are the standard working hours?",
        "What is the termination notice period?",
        "How do I contact the HR department?",
        # test_product_guide.md
        "What are the SmartHome Hub automation features?",
        "What is the warranty period for the SmartHome Hub?",
        "What should I do if a device is not connecting?",
        # test_security_policy.docx
        "How do I report a security incident?",
        "How often must passwords be changed?",
        "What are the visitor access rules?",
        # cross-doc / negative
        "What is the company's policy on remote work?",
        "Tell me about the SmartHome Hub voice control.",
    ]

    print("\n" + "=" * 60)
    print("FULL AGENT Q&A (retrieval + LLM + citations)")
    print("=" * 60)
    for q in questions:
        print(f"\n>>> Q: {q}")
        try:
            answer = await agent.answer(q)
            print(f"<<< A: {answer}")
        except Exception as exc:  # noqa: BLE001
            print(f"<<< ERROR: {exc}")
    print("=" * 60)


async def main():
    vs = VectorStore()
    n_chunks = index_sample_docs(vs)

    agent = RAGAgent()
    # Refresh retriever so it sees the newly indexed data
    agent.retriever.refresh()

    summary = run_retrieval_eval(agent)
    await run_agent_qa(agent)

    # Final pass/fail
    passed = summary.get("passed", False)
    print("\n" + ("RESULT: PASS" if passed else "RESULT: FAIL") +
          f"  (recall@{settings.eval_recall_at} threshold = {settings.eval_threshold})")


if __name__ == "__main__":
    asyncio.run(main())
