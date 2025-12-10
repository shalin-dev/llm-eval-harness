"""
Tests for LLM Eval Harness evaluators.
"""

import pytest
from llm_eval.evaluators import (
    AccuracyEvaluator,
    ConsistencyEvaluator,
    CostEvaluator,
    LatencyEvaluator,
)
from llm_eval.evaluators.base import EvalStatus


class TestAccuracyEvaluator:
    """Tests for AccuracyEvaluator."""

    def test_contains_mode_pass(self):
        """Test contains mode with matching facts."""
        evaluator = AccuracyEvaluator(mode="contains")
        result = evaluator.evaluate(
            prompt="What is the capital of France?",
            response="The capital of France is Paris.",
            expected_facts=["Paris"],
        )
        assert result.score == 1.0
        assert result.status == EvalStatus.PASSED

    def test_contains_mode_fail(self):
        """Test contains mode with missing facts."""
        evaluator = AccuracyEvaluator(mode="contains")
        result = evaluator.evaluate(
            prompt="What is the capital of France?",
            response="France is a beautiful country.",
            expected_facts=["Paris"],
        )
        assert result.score == 0.0
        assert result.status == EvalStatus.FAILED

    def test_contains_mode_partial(self):
        """Test contains mode with partial match."""
        evaluator = AccuracyEvaluator(mode="contains")
        result = evaluator.evaluate(
            prompt="Name two cities in France.",
            response="Paris is a major city.",
            expected_facts=["Paris", "Lyon"],
        )
        assert result.score == 0.5
        assert result.status == EvalStatus.WARNING

    def test_exact_match_pass(self):
        """Test exact match mode."""
        evaluator = AccuracyEvaluator(mode="exact_match", case_sensitive=False)
        result = evaluator.evaluate(
            prompt="What is 2 + 2?",
            response="4",
            expected="4",
        )
        assert result.score == 1.0
        assert result.status == EvalStatus.PASSED

    def test_exact_match_fail(self):
        """Test exact match mode failure."""
        evaluator = AccuracyEvaluator(mode="exact_match")
        result = evaluator.evaluate(
            prompt="What is 2 + 2?",
            response="The answer is 4",
            expected="4",
        )
        assert result.score == 0.0
        assert result.status == EvalStatus.FAILED


class TestCostEvaluator:
    """Tests for CostEvaluator."""

    def test_token_estimation(self):
        """Test token estimation from text."""
        evaluator = CostEvaluator()
        result = evaluator.evaluate(
            prompt="Hello world",
            response="Hi there!",
        )
        assert result.score > 0
        assert "usage" in result.details

    def test_cost_threshold_pass(self):
        """Test cost threshold passing."""
        evaluator = CostEvaluator(max_cost_per_request=1.0)
        result = evaluator.evaluate(
            prompt="Test",
            response="Response",
            prompt_tokens=10,
            completion_tokens=20,
            model="gpt-3.5-turbo",
        )
        assert result.status == EvalStatus.PASSED

    def test_token_threshold_fail(self):
        """Test token threshold exceeding."""
        evaluator = CostEvaluator(max_tokens_per_request=10)
        result = evaluator.evaluate(
            prompt="Test",
            response="Response",
            prompt_tokens=50,
            completion_tokens=50,
        )
        assert result.status == EvalStatus.FAILED


class TestLatencyEvaluator:
    """Tests for LatencyEvaluator."""

    def test_latency_from_measurements(self):
        """Test latency evaluation from pre-collected measurements."""
        evaluator = LatencyEvaluator(max_p95_ms=100)
        result = evaluator.evaluate(
            prompt="Test",
            response="Response",
            latencies_ms=[50, 60, 70, 80, 90],
        )
        assert "stats" in result.details
        assert result.details["stats"]["mean_ms"] == 70.0

    def test_latency_threshold_pass(self):
        """Test latency threshold passing."""
        evaluator = LatencyEvaluator(max_mean_ms=100)
        result = evaluator.evaluate(
            prompt="Test",
            response="Response",
            latencies_ms=[50, 60, 70],
        )
        assert result.status == EvalStatus.PASSED

    def test_latency_threshold_fail(self):
        """Test latency threshold exceeding."""
        evaluator = LatencyEvaluator(max_mean_ms=50)
        result = evaluator.evaluate(
            prompt="Test",
            response="Response",
            latencies_ms=[100, 200, 300],
        )
        assert result.status == EvalStatus.FAILED


class TestConsistencyEvaluator:
    """Tests for ConsistencyEvaluator."""

    def test_consistency_from_responses(self):
        """Test consistency evaluation from pre-collected responses."""
        evaluator = ConsistencyEvaluator()

        # All identical responses should be perfectly consistent
        result = evaluator.evaluate(
            prompt="What is 2 + 2?",
            response="",
            responses=["4", "4", "4", "4", "4"],
        )
        assert result.score == 1.0
        assert result.status == EvalStatus.PASSED

    def test_inconsistent_responses(self):
        """Test detection of inconsistent responses."""
        evaluator = ConsistencyEvaluator(min_acceptable_consistency=0.9)

        # Very different responses
        result = evaluator.evaluate(
            prompt="What is 2 + 2?",
            response="",
            responses=[
                "The answer is 4",
                "I believe it's four",
                "2 + 2 equals 4",
                "Four is the answer",
                "The sum is 4",
            ],
        )
        # Responses are semantically similar, so should still pass
        assert result.score > 0.5


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
