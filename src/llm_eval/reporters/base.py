"""
Base classes for evaluation reporters.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional

from llm_eval.evaluators.base import EvalResult, EvalSuite


@dataclass
class EvalReport:
    """
    Complete evaluation report containing all results and metadata.

    Attributes:
        name: Report name/title
        description: Report description
        model: Model being evaluated
        timestamp: When the evaluation was run
        suites: List of evaluation suites
        summary: Aggregated summary statistics
        metadata: Additional report metadata
    """

    name: str
    description: str = ""
    model: str = ""
    timestamp: datetime = field(default_factory=datetime.utcnow)
    suites: list[EvalSuite] = field(default_factory=list)
    results: list[EvalResult] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def add_suite(self, suite: EvalSuite) -> None:
        """Add an evaluation suite to the report."""
        self.suites.append(suite)

    def add_result(self, result: EvalResult) -> None:
        """Add a standalone result to the report."""
        self.results.append(result)

    def calculate_summary(self) -> dict[str, Any]:
        """Calculate summary statistics from all results."""
        all_results = self.results.copy()
        for suite in self.suites:
            all_results.extend(suite.results)

        if not all_results:
            return {}

        # Calculate statistics
        scores = [r.score for r in all_results]
        passed = sum(1 for r in all_results if r.status.value == "passed")
        failed = sum(1 for r in all_results if r.status.value == "failed")
        warnings = sum(1 for r in all_results if r.status.value == "warning")
        errors = sum(1 for r in all_results if r.status.value == "error")

        # Group by evaluator
        by_evaluator: dict[str, list[float]] = {}
        for r in all_results:
            if r.evaluator_name not in by_evaluator:
                by_evaluator[r.evaluator_name] = []
            by_evaluator[r.evaluator_name].append(r.score)

        self.summary = {
            "total_evaluations": len(all_results),
            "total_suites": len(self.suites),
            "passed": passed,
            "failed": failed,
            "warnings": warnings,
            "errors": errors,
            "pass_rate": passed / len(all_results) if all_results else 0,
            "avg_score": sum(scores) / len(scores) if scores else 0,
            "min_score": min(scores) if scores else 0,
            "max_score": max(scores) if scores else 0,
            "by_evaluator": {
                name: {
                    "count": len(scores_list),
                    "avg_score": sum(scores_list) / len(scores_list),
                }
                for name, scores_list in by_evaluator.items()
            },
        }
        return self.summary

    def to_dict(self) -> dict[str, Any]:
        """Convert report to dictionary."""
        if not self.summary:
            self.calculate_summary()

        return {
            "name": self.name,
            "description": self.description,
            "model": self.model,
            "timestamp": self.timestamp.isoformat(),
            "suites": [s.to_dict() for s in self.suites],
            "results": [r.to_dict() for r in self.results],
            "summary": self.summary,
            "metadata": self.metadata,
        }


class BaseReporter(ABC):
    """
    Abstract base class for report generators.

    Subclasses implement specific output formats (console, JSON, HTML, etc.)
    """

    @abstractmethod
    def generate(self, report: EvalReport, output_path: Optional[str] = None) -> str:
        """
        Generate a report.

        Args:
            report: The evaluation report to generate
            output_path: Optional path to write the report

        Returns:
            The generated report content (or path if written to file)
        """
        pass

    @abstractmethod
    def format_result(self, result: EvalResult) -> str:
        """Format a single result for display."""
        pass
