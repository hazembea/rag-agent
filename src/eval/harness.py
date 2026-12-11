# =============================================================================
# RAG Agent — Evaluation Harness
# =============================================================================
# Measures recall@k: does the correct document appear in top-k results?
# Target: recall@5 > 85%
# =============================================================================

from __future__ import annotations

import json
from pathlib import Path
from typing import List

from llama_index.core.schema import NodeWithScore

from src.agent.graph import RAGAgent


class EvalResult:
    """Result of a single evaluation case."""

    def __init__(
        self,
        question: str,
        expected_source: str,
        retrieved_sources: List[str],
        hit: bool,
        rank: int | None,
    ) -> None:
        self.question = question
        self.expected_source = expected_source
        self.retrieved_sources = retrieved_sources
        self.hit = hit
        self.rank = rank


class EvalHarness:
    """Runs retrieval evaluation against a set of test cases."""

    def __init__(self, agent: RAGAgent, recall_at: int = 5) -> None:
        self.agent = agent
        self.recall_at = recall_at
        self.retriever = agent.get_retriever()

    def run_case(
        self,
        question: str,
        expected_source: str,
    ) -> EvalResult:
        """Run a single evaluation case.

        Args:
            question: The user question.
            expected_source: Expected file name (e.g., "policy.pdf").

        Returns:
            EvalResult with hit/miss and rank.
        """
        nodes = self.retriever.retrieve(question)
        retrieved_sources = [
            (node.node.metadata or {}).get("file_name", "unknown")
            for node in nodes[: self.recall_at]
        ]

        hit = expected_source in retrieved_sources
        rank = None
        if hit:
            rank = retrieved_sources.index(expected_source) + 1

        return EvalResult(
            question=question,
            expected_source=expected_source,
            retrieved_sources=retrieved_sources,
            hit=hit,
            rank=rank,
        )

    def run_all(self, test_cases: List[dict]) -> List[EvalResult]:
        """Run all test cases.

        Each test case dict should have: question, expected_source.
        """
        results: List[EvalResult] = []
        for case in test_cases:
            result = self.run_case(
                question=case["question"],
                expected_source=case["expected_source"],
            )
            results.append(result)
        return results

    def summary(self, results: List[EvalResult]) -> dict:
        """Compute evaluation summary metrics."""
        total = len(results)
        hits = sum(1 for r in results if r.hit)
        recall_at_k = hits / total if total > 0 else 0.0
        avg_rank = (
            sum(r.rank for r in results if r.rank is not None)
            / max(1, sum(1 for r in results if r.rank is not None))
        )

        return {
            "total_cases": total,
            "hits": hits,
            "misses": total - hits,
            f"recall@{self.recall_at}": round(recall_at_k, 4),
            f"recall@{self.recall_at}_percent": round(recall_at_k * 100, 2),
            "avg_rank": round(avg_rank, 2),
            "passed": recall_at_k >= self.agent.settings.eval_threshold,
            "threshold": self.agent.settings.eval_threshold,
        }

    def save_report(
        self,
        results: List[EvalResult],
        output_path: str | Path = "eval_report.json",
    ) -> None:
        """Save evaluation results to JSON."""
        report = {
            "summary": self.summary(results),
            "cases": [
                {
                    "question": r.question,
                    "expected_source": r.expected_source,
                    "retrieved_sources": r.retrieved_sources,
                    "hit": r.hit,
                    "rank": r.rank,
                }
                for r in results
            ],
        }
        Path(output_path).write_text(json.dumps(report, indent=2))
        print(f"[EVAL] Report saved to {output_path}")


def main() -> None:
    """Run the eval harness when executed as ``python -m src.eval.harness``."""
    import json
    from pathlib import Path

    from src.agent.graph import RAGAgent
    from src.config import settings

    agent = RAGAgent()

    test_cases_path = Path(__file__).resolve().parent / "test_cases.json"
    with open(test_cases_path, "r", encoding="utf-8") as f:
        test_cases = json.load(f)

    harness = EvalHarness(agent, recall_at=settings.eval_recall_at)
    results = harness.run_all(test_cases)
    summary = harness.summary(results)

    print("\n" + "=" * 60)
    print("RETRIEVAL EVALUATION RESULTS")
    print("=" * 60)
    for r in results:
        status = "HIT" if r.hit else "MISS"
        print(
            f"  [{status}] Q{r.question[:45]:45s} expected={r.expected_source:30s} "
            f"rank={r.rank} retrieved={r.retrieved_sources}"
        )
    print("-" * 60)
    for k, v in summary.items():
        print(f"  {k}: {v}")
    print("=" * 60)
    print("RESULT: PASS" if summary.get("passed") else "RESULT: FAIL")


if __name__ == "__main__":
    main()