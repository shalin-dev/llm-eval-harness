"""
Consistency evaluator for testing LLM response stability.

Tests if the model gives consistent answers to the same question across multiple runs.
This is critical for production reliability - users expect consistent behavior.
"""

from typing import Any, Callable, Optional
import numpy as np

from llm_eval.evaluators.base import BaseEvaluator, EvalResult, EvalStatus


class ConsistencyEvaluator(BaseEvaluator):
    """
    Evaluator for testing response consistency across multiple runs.

    Measures how similar responses are when the same prompt is sent multiple times.
    Uses semantic similarity to compare responses, not exact string matching.

    Example:
        >>> evaluator = ConsistencyEvaluator(n_runs=5, similarity_threshold=0.8)
        >>> result = evaluator.evaluate(
        ...     prompt="What is 2 + 2?",
        ...     response="",  # Not used directly
        ...     run_fn=lambda p: llm.complete(p)  # Function to run the LLM
        ... )
        >>> print(f"Consistency: {result.score:.2%}")
    """

    def __init__(
        self,
        name: Optional[str] = None,
        n_runs: int = 5,
        similarity_threshold: float = 0.85,
        min_acceptable_consistency: float = 0.7,
        config: Optional[dict[str, Any]] = None,
    ):
        """
        Initialize the consistency evaluator.

        Args:
            name: Optional custom name
            n_runs: Number of times to run the prompt
            similarity_threshold: Threshold for considering two responses "consistent"
            min_acceptable_consistency: Minimum average similarity for passing
            config: Additional configuration
        """
        super().__init__(name=name, config=config)
        self.n_runs = n_runs
        self.similarity_threshold = similarity_threshold
        self.min_acceptable_consistency = min_acceptable_consistency
        self._embedder = None

    def _get_embedder(self) -> Any:
        """Lazy load the sentence transformer."""
        if self._embedder is None:
            try:
                from sentence_transformers import SentenceTransformer

                self._embedder = SentenceTransformer("all-MiniLM-L6-v2")
            except ImportError:
                raise ImportError(
                    "sentence-transformers is required for consistency evaluation. "
                    "Install with: pip install sentence-transformers"
                )
        return self._embedder

    def evaluate(
        self,
        prompt: str,
        response: str,
        run_fn: Optional[Callable[[str], str]] = None,
        responses: Optional[list[str]] = None,
        **kwargs: Any,
    ) -> EvalResult:
        """
        Evaluate response consistency.

        Either provide a run_fn to generate responses, or provide pre-collected responses.

        Args:
            prompt: The input prompt
            response: Ignored if run_fn or responses provided
            run_fn: Function that takes a prompt and returns a response
            responses: Pre-collected list of responses to analyze
            **kwargs: Additional arguments

        Returns:
            EvalResult with consistency score and details
        """
        # Get responses
        if responses is not None:
            all_responses = responses
        elif run_fn is not None:
            all_responses = self._collect_responses(prompt, run_fn)
        else:
            return self._create_result(
                score=0.0,
                status=EvalStatus.ERROR,
                message="Must provide either run_fn or responses parameter",
            )

        if len(all_responses) < 2:
            return self._create_result(
                score=0.0,
                status=EvalStatus.ERROR,
                message=f"Need at least 2 responses, got {len(all_responses)}",
            )

        # Calculate pairwise similarities
        try:
            similarities = self._calculate_similarities(all_responses)
            return self._analyze_consistency(all_responses, similarities)
        except Exception as e:
            return self._create_result(
                score=0.0,
                status=EvalStatus.ERROR,
                message=f"Consistency evaluation failed: {str(e)}",
            )

    def _collect_responses(
        self, prompt: str, run_fn: Callable[[str], str]
    ) -> list[str]:
        """Run the prompt multiple times and collect responses."""
        responses = []
        for _ in range(self.n_runs):
            try:
                response = run_fn(prompt)
                responses.append(response)
            except Exception as e:
                # Log but continue - we want partial results
                responses.append(f"[ERROR: {str(e)}]")
        return responses

    def _calculate_similarities(self, responses: list[str]) -> np.ndarray:
        """Calculate pairwise semantic similarities between responses."""
        from sklearn.metrics.pairwise import cosine_similarity

        embedder = self._get_embedder()
        embeddings = embedder.encode(responses)

        # Calculate pairwise cosine similarities
        similarity_matrix = cosine_similarity(embeddings)
        return similarity_matrix

    def _analyze_consistency(
        self, responses: list[str], similarities: np.ndarray
    ) -> EvalResult:
        """Analyze the consistency from similarity matrix."""
        n = len(responses)

        # Get upper triangle (excluding diagonal) for pairwise comparisons
        upper_triangle_indices = np.triu_indices(n, k=1)
        pairwise_similarities = similarities[upper_triangle_indices]

        # Calculate statistics
        avg_similarity = float(np.mean(pairwise_similarities))
        min_similarity = float(np.min(pairwise_similarities))
        max_similarity = float(np.max(pairwise_similarities))
        std_similarity = float(np.std(pairwise_similarities))

        # Count consistent pairs
        consistent_pairs = int(np.sum(pairwise_similarities >= self.similarity_threshold))
        total_pairs = len(pairwise_similarities)
        consistency_ratio = consistent_pairs / total_pairs

        # Determine status
        score = avg_similarity
        if avg_similarity >= self.min_acceptable_consistency:
            if consistency_ratio >= 0.8:
                status = EvalStatus.PASSED
                message = f"Highly consistent: {consistency_ratio:.0%} of response pairs are similar"
            else:
                status = EvalStatus.WARNING
                message = f"Mostly consistent: {consistency_ratio:.0%} similar pairs, avg similarity {avg_similarity:.2%}"
        else:
            status = EvalStatus.FAILED
            message = f"Inconsistent responses: avg similarity {avg_similarity:.2%} below threshold {self.min_acceptable_consistency:.2%}"

        # Find the most different responses for debugging
        if min_similarity < self.similarity_threshold:
            min_idx = np.unravel_index(
                np.argmin(similarities + np.eye(n) * 2), similarities.shape
            )
            most_different = {
                "response_a_index": int(min_idx[0]),
                "response_b_index": int(min_idx[1]),
                "response_a_preview": responses[min_idx[0]][:200],
                "response_b_preview": responses[min_idx[1]][:200],
                "similarity": min_similarity,
            }
        else:
            most_different = None

        return self._create_result(
            score=score,
            status=status,
            message=message,
            details={
                "n_runs": n,
                "avg_similarity": avg_similarity,
                "min_similarity": min_similarity,
                "max_similarity": max_similarity,
                "std_similarity": std_similarity,
                "consistent_pairs": consistent_pairs,
                "total_pairs": total_pairs,
                "consistency_ratio": consistency_ratio,
                "similarity_threshold": self.similarity_threshold,
                "most_different": most_different,
                "response_previews": [r[:100] for r in responses],
            },
        )


class TemperatureConsistencyEvaluator(ConsistencyEvaluator):
    """
    Specialized evaluator for testing consistency across different temperatures.

    Useful for understanding how temperature affects response quality and consistency.
    """

    def __init__(
        self,
        name: Optional[str] = None,
        temperatures: Optional[list[float]] = None,
        runs_per_temp: int = 3,
        config: Optional[dict[str, Any]] = None,
    ):
        """
        Initialize temperature consistency evaluator.

        Args:
            name: Optional custom name
            temperatures: List of temperatures to test (default: [0.0, 0.3, 0.7, 1.0])
            runs_per_temp: Number of runs per temperature setting
            config: Additional configuration
        """
        super().__init__(
            name=name or "TemperatureConsistencyEvaluator",
            n_runs=runs_per_temp,
            config=config,
        )
        self.temperatures = temperatures or [0.0, 0.3, 0.7, 1.0]
        self.runs_per_temp = runs_per_temp

    def evaluate(
        self,
        prompt: str,
        response: str,
        run_fn: Optional[Callable[[str, float], str]] = None,
        **kwargs: Any,
    ) -> EvalResult:
        """
        Evaluate consistency across temperatures.

        Args:
            prompt: The input prompt
            response: Ignored
            run_fn: Function(prompt, temperature) -> response
            **kwargs: Additional arguments

        Returns:
            EvalResult with per-temperature consistency analysis
        """
        if run_fn is None:
            return self._create_result(
                score=0.0,
                status=EvalStatus.ERROR,
                message="run_fn(prompt, temperature) is required",
            )

        temp_results = {}
        for temp in self.temperatures:
            # Collect responses at this temperature
            responses = []
            for _ in range(self.runs_per_temp):
                try:
                    resp = run_fn(prompt, temp)
                    responses.append(resp)
                except Exception as e:
                    responses.append(f"[ERROR: {str(e)}]")

            # Analyze consistency for this temperature
            if len(responses) >= 2:
                try:
                    similarities = self._calculate_similarities(responses)
                    avg_sim = float(np.mean(similarities[np.triu_indices(len(responses), k=1)]))
                except Exception:
                    avg_sim = 0.0
            else:
                avg_sim = 0.0

            temp_results[temp] = {
                "avg_similarity": avg_sim,
                "responses": [r[:100] for r in responses],
            }

        # Overall score is weighted average, preferring lower temperatures
        weights = [1.0 / (1.0 + t) for t in self.temperatures]
        total_weight = sum(weights)
        overall_score = sum(
            w * temp_results[t]["avg_similarity"]
            for w, t in zip(weights, self.temperatures)
        ) / total_weight

        status = (
            EvalStatus.PASSED
            if overall_score >= self.min_acceptable_consistency
            else EvalStatus.FAILED
        )

        return self._create_result(
            score=overall_score,
            status=status,
            message=f"Temperature consistency analysis across {len(self.temperatures)} settings",
            details={
                "temperatures": self.temperatures,
                "per_temperature": temp_results,
                "runs_per_temp": self.runs_per_temp,
            },
        )
