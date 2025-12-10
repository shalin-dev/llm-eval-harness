"""
JSON reporter for machine-readable output.

Generates JSON reports suitable for programmatic processing and storage.
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from llm_eval.evaluators.base import EvalResult
from llm_eval.reporters.base import BaseReporter, EvalReport


class JSONReporter(BaseReporter):
    """
    Reporter that outputs evaluation results as JSON.

    Useful for:
    - Storing results for later analysis
    - Integration with other tools
    - Comparison across evaluation runs

    Example:
        >>> reporter = JSONReporter(pretty=True)
        >>> reporter.generate(report, "results.json")
    """

    def __init__(
        self,
        pretty: bool = True,
        include_metadata: bool = True,
        include_details: bool = True,
    ):
        """
        Initialize JSON reporter.

        Args:
            pretty: Whether to format JSON with indentation
            include_metadata: Whether to include metadata in output
            include_details: Whether to include detailed results
        """
        self.pretty = pretty
        self.include_metadata = include_metadata
        self.include_details = include_details

    def generate(self, report: EvalReport, output_path: Optional[str] = None) -> str:
        """
        Generate JSON report.

        Args:
            report: The evaluation report
            output_path: Path to write JSON file

        Returns:
            JSON string or file path if output_path provided
        """
        # Calculate summary if needed
        if not report.summary:
            report.calculate_summary()

        # Build output dictionary
        output = self._build_output(report)

        # Serialize to JSON
        indent = 2 if self.pretty else None
        json_str = json.dumps(output, indent=indent, default=self._json_serializer)

        # Write to file if path provided
        if output_path:
            path = Path(output_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json_str)
            return str(path)

        return json_str

    def _build_output(self, report: EvalReport) -> dict[str, Any]:
        """Build the output dictionary."""
        output = {
            "report_name": report.name,
            "description": report.description,
            "model": report.model,
            "timestamp": report.timestamp.isoformat(),
            "summary": report.summary,
        }

        # Add results
        output["results"] = []
        for result in report.results:
            result_dict = self._format_result_dict(result)
            output["results"].append(result_dict)

        # Add suites
        output["suites"] = []
        for suite in report.suites:
            suite_dict = {
                "test_id": suite.test_id,
                "prompt": suite.prompt,
                "response": suite.response[:1000] if self.include_details else "",
                "model": suite.model,
                "overall_score": suite.overall_score,
                "passed": suite.passed,
                "results": [self._format_result_dict(r) for r in suite.results],
            }
            if self.include_metadata:
                suite_dict["metadata"] = suite.metadata
            output["suites"].append(suite_dict)

        # Add metadata
        if self.include_metadata:
            output["metadata"] = report.metadata

        return output

    def _format_result_dict(self, result: EvalResult) -> dict[str, Any]:
        """Format a result for JSON output."""
        output = {
            "evaluator": result.evaluator_name,
            "score": result.score,
            "status": result.status.value,
            "message": result.message,
            "timestamp": result.timestamp.isoformat(),
        }

        if self.include_details:
            output["details"] = result.details

        if self.include_metadata:
            output["metadata"] = result.metadata

        return output

    def format_result(self, result: EvalResult) -> str:
        """Format a single result as JSON."""
        return json.dumps(
            self._format_result_dict(result),
            indent=2 if self.pretty else None,
            default=self._json_serializer,
        )

    def _json_serializer(self, obj: Any) -> Any:
        """Custom JSON serializer for non-standard types."""
        if isinstance(obj, datetime):
            return obj.isoformat()
        if hasattr(obj, "to_dict"):
            return obj.to_dict()
        if hasattr(obj, "__dict__"):
            return obj.__dict__
        return str(obj)

    @staticmethod
    def load_report(path: str) -> dict[str, Any]:
        """
        Load a previously saved JSON report.

        Args:
            path: Path to the JSON file

        Returns:
            Dictionary containing report data
        """
        with open(path) as f:
            return json.load(f)

    @staticmethod
    def compare_reports(report1_path: str, report2_path: str) -> dict[str, Any]:
        """
        Compare two JSON reports.

        Args:
            report1_path: Path to first report
            report2_path: Path to second report

        Returns:
            Dictionary with comparison results
        """
        report1 = JSONReporter.load_report(report1_path)
        report2 = JSONReporter.load_report(report2_path)

        comparison = {
            "report1": {
                "name": report1.get("report_name"),
                "model": report1.get("model"),
                "summary": report1.get("summary", {}),
            },
            "report2": {
                "name": report2.get("report_name"),
                "model": report2.get("model"),
                "summary": report2.get("summary", {}),
            },
            "comparison": {},
        }

        # Compare key metrics
        s1 = report1.get("summary", {})
        s2 = report2.get("summary", {})

        for metric in ["avg_score", "pass_rate", "total_evaluations"]:
            v1 = s1.get(metric, 0)
            v2 = s2.get(metric, 0)
            diff = v2 - v1
            comparison["comparison"][metric] = {
                "report1": v1,
                "report2": v2,
                "difference": diff,
                "improved": diff > 0,
            }

        return comparison
