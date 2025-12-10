"""
Latency evaluator for response time tracking.

Measures and analyzes LLM response times, critical for production systems
where user experience depends on fast responses.
"""

import time
from dataclasses import dataclass
from typing import Any, Callable, Optional
import statistics

from llm_eval.evaluators.base import BaseEvaluator, EvalResult, EvalStatus


@dataclass
class LatencyStats:
    """Statistics for latency measurements."""

    mean: float
    median: float
    p50: float
    p90: float
    p95: float
    p99: float
    min: float
    max: float
    std: float
    samples: int

    def to_dict(self) -> dict[str, float]:
        return {
            "mean_ms": self.mean,
            "median_ms": self.median,
            "p50_ms": self.p50,
            "p90_ms": self.p90,
            "p95_ms": self.p95,
            "p99_ms": self.p99,
            "min_ms": self.min,
            "max_ms": self.max,
            "std_ms": self.std,
            "samples": self.samples,
        }


class LatencyEvaluator(BaseEvaluator):
    """
    Evaluator for measuring and analyzing LLM response latency.

    Collects timing data and computes percentile statistics.
    Can evaluate against SLO (Service Level Objective) thresholds.

    Example:
        >>> evaluator = LatencyEvaluator(
        ...     max_p95_ms=3000,  # 95th percentile should be under 3s
        ...     max_p99_ms=5000   # 99th percentile should be under 5s
        ... )
        >>> result = evaluator.evaluate(
        ...     prompt="Explain quantum computing",
        ...     response="",
        ...     run_fn=lambda p: llm.complete(p),
        ...     n_samples=10
        ... )
    """

    def __init__(
        self,
        name: Optional[str] = None,
        max_mean_ms: Optional[float] = None,
        max_p50_ms: Optional[float] = None,
        max_p90_ms: Optional[float] = None,
        max_p95_ms: Optional[float] = None,
        max_p99_ms: Optional[float] = None,
        config: Optional[dict[str, Any]] = None,
    ):
        """
        Initialize the latency evaluator.

        Args:
            name: Optional custom name
            max_mean_ms: Maximum acceptable mean latency in milliseconds
            max_p50_ms: Maximum acceptable p50 (median) latency
            max_p90_ms: Maximum acceptable p90 latency
            max_p95_ms: Maximum acceptable p95 latency
            max_p99_ms: Maximum acceptable p99 latency
            config: Additional configuration
        """
        super().__init__(name=name, config=config)
        self.thresholds = {
            "mean": max_mean_ms,
            "p50": max_p50_ms,
            "p90": max_p90_ms,
            "p95": max_p95_ms,
            "p99": max_p99_ms,
        }

    def evaluate(
        self,
        prompt: str,
        response: str,
        run_fn: Optional[Callable[[str], str]] = None,
        latencies_ms: Optional[list[float]] = None,
        n_samples: int = 5,
        warmup_runs: int = 1,
        **kwargs: Any,
    ) -> EvalResult:
        """
        Evaluate latency performance.

        Args:
            prompt: The input prompt
            response: Ignored if run_fn provided
            run_fn: Function to run the LLM and measure timing
            latencies_ms: Pre-collected latency measurements in milliseconds
            n_samples: Number of samples to collect if using run_fn
            warmup_runs: Number of warmup runs before measuring
            **kwargs: Additional arguments

        Returns:
            EvalResult with latency statistics and threshold checks
        """
        if latencies_ms is not None:
            measurements = latencies_ms
        elif run_fn is not None:
            measurements = self._collect_latencies(
                prompt, run_fn, n_samples, warmup_runs
            )
        else:
            return self._create_result(
                score=0.0,
                status=EvalStatus.ERROR,
                message="Must provide either run_fn or latencies_ms",
            )

        if not measurements:
            return self._create_result(
                score=0.0,
                status=EvalStatus.ERROR,
                message="No latency measurements collected",
            )

        stats = self._compute_stats(measurements)
        return self._evaluate_against_thresholds(stats)

    def _collect_latencies(
        self,
        prompt: str,
        run_fn: Callable[[str], str],
        n_samples: int,
        warmup_runs: int,
    ) -> list[float]:
        """Collect latency measurements."""
        # Warmup runs
        for _ in range(warmup_runs):
            try:
                run_fn(prompt)
            except Exception:
                pass

        # Actual measurements
        measurements = []
        for _ in range(n_samples):
            start = time.perf_counter()
            try:
                run_fn(prompt)
                end = time.perf_counter()
                latency_ms = (end - start) * 1000
                measurements.append(latency_ms)
            except Exception:
                # Don't include failed runs in latency stats
                pass

        return measurements

    def _compute_stats(self, measurements: list[float]) -> LatencyStats:
        """Compute latency statistics from measurements."""
        sorted_measurements = sorted(measurements)
        n = len(sorted_measurements)

        def percentile(p: float) -> float:
            """Calculate percentile value."""
            if n == 1:
                return sorted_measurements[0]
            k = (n - 1) * (p / 100)
            f = int(k)
            c = f + 1 if f + 1 < n else f
            return sorted_measurements[f] + (k - f) * (
                sorted_measurements[c] - sorted_measurements[f]
            )

        return LatencyStats(
            mean=statistics.mean(measurements),
            median=statistics.median(measurements),
            p50=percentile(50),
            p90=percentile(90),
            p95=percentile(95),
            p99=percentile(99),
            min=min(measurements),
            max=max(measurements),
            std=statistics.stdev(measurements) if n > 1 else 0.0,
            samples=n,
        )

    def _evaluate_against_thresholds(self, stats: LatencyStats) -> EvalResult:
        """Evaluate latency stats against configured thresholds."""
        violations = []
        checks = []

        stat_values = {
            "mean": stats.mean,
            "p50": stats.p50,
            "p90": stats.p90,
            "p95": stats.p95,
            "p99": stats.p99,
        }

        for metric, threshold in self.thresholds.items():
            if threshold is not None:
                actual = stat_values[metric]
                passed = actual <= threshold
                checks.append(
                    {
                        "metric": metric,
                        "threshold_ms": threshold,
                        "actual_ms": actual,
                        "passed": passed,
                    }
                )
                if not passed:
                    violations.append(f"{metric}: {actual:.1f}ms > {threshold:.1f}ms")

        # Calculate score based on how well we meet thresholds
        if not checks:
            # No thresholds configured, just report stats
            score = 1.0
            status = EvalStatus.PASSED
            message = f"Latency stats: mean={stats.mean:.1f}ms, p95={stats.p95:.1f}ms"
        else:
            passed_checks = sum(1 for c in checks if c["passed"])
            score = passed_checks / len(checks)

            if score == 1.0:
                status = EvalStatus.PASSED
                message = f"All {len(checks)} latency thresholds met"
            elif score >= 0.5:
                status = EvalStatus.WARNING
                message = f"Some latency thresholds exceeded: {', '.join(violations)}"
            else:
                status = EvalStatus.FAILED
                message = f"Multiple latency thresholds exceeded: {', '.join(violations)}"

        return self._create_result(
            score=score,
            status=status,
            message=message,
            details={
                "stats": stats.to_dict(),
                "threshold_checks": checks,
                "violations": violations,
            },
        )

    @staticmethod
    def measure_single(run_fn: Callable[[], Any]) -> float:
        """
        Utility method to measure a single call's latency.

        Args:
            run_fn: Function to measure

        Returns:
            Latency in milliseconds
        """
        start = time.perf_counter()
        run_fn()
        end = time.perf_counter()
        return (end - start) * 1000


class TimeToFirstTokenEvaluator(BaseEvaluator):
    """
    Evaluator for measuring time to first token (TTFT).

    Critical metric for streaming responses - how quickly does the user
    see the first token?
    """

    def __init__(
        self,
        name: Optional[str] = None,
        max_ttft_ms: float = 1000.0,
        config: Optional[dict[str, Any]] = None,
    ):
        """
        Initialize TTFT evaluator.

        Args:
            name: Optional custom name
            max_ttft_ms: Maximum acceptable time to first token
            config: Additional configuration
        """
        super().__init__(name=name or "TTFTEvaluator", config=config)
        self.max_ttft_ms = max_ttft_ms

    def evaluate(
        self,
        prompt: str,
        response: str,
        ttft_ms: Optional[float] = None,
        **kwargs: Any,
    ) -> EvalResult:
        """
        Evaluate time to first token.

        Args:
            prompt: The input prompt
            response: The response (for context)
            ttft_ms: Measured time to first token in milliseconds
            **kwargs: Additional arguments

        Returns:
            EvalResult with TTFT evaluation
        """
        if ttft_ms is None:
            return self._create_result(
                score=0.0,
                status=EvalStatus.ERROR,
                message="ttft_ms must be provided",
            )

        score = min(1.0, self.max_ttft_ms / ttft_ms) if ttft_ms > 0 else 1.0
        passed = ttft_ms <= self.max_ttft_ms

        return self._create_result(
            score=score if passed else score * 0.5,
            status=EvalStatus.PASSED if passed else EvalStatus.FAILED,
            message=f"TTFT: {ttft_ms:.1f}ms (threshold: {self.max_ttft_ms:.1f}ms)",
            details={
                "ttft_ms": ttft_ms,
                "threshold_ms": self.max_ttft_ms,
                "passed": passed,
            },
        )
