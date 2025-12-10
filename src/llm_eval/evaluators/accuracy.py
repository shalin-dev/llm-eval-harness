"""
Accuracy evaluator for factual correctness.

Checks if LLM responses contain expected facts or match ground truth answers.
"""

from typing import Any, Optional

from llm_eval.evaluators.base import BaseEvaluator, EvalResult, EvalStatus


class AccuracyEvaluator(BaseEvaluator):
    """
    Evaluator for checking factual accuracy of LLM responses.

    Supports multiple accuracy checking modes:
    - exact_match: Response must exactly match expected answer
    - contains: Response must contain expected facts
    - semantic: Uses embedding similarity for semantic matching

    Example:
        >>> evaluator = AccuracyEvaluator(mode="contains")
        >>> result = evaluator.evaluate(
        ...     prompt="What is the capital of France?",
        ...     response="The capital of France is Paris.",
        ...     expected_facts=["Paris"]
        ... )
        >>> result.score
        1.0
    """

    def __init__(
        self,
        name: Optional[str] = None,
        mode: str = "contains",
        case_sensitive: bool = False,
        similarity_threshold: float = 0.85,
        config: Optional[dict[str, Any]] = None,
    ):
        """
        Initialize the accuracy evaluator.

        Args:
            name: Optional custom name
            mode: Matching mode ("exact_match", "contains", "semantic")
            case_sensitive: Whether to use case-sensitive matching
            similarity_threshold: Threshold for semantic similarity (0.0 to 1.0)
            config: Additional configuration
        """
        super().__init__(name=name, config=config)
        self.mode = mode
        self.case_sensitive = case_sensitive
        self.similarity_threshold = similarity_threshold
        self._embedder = None

    def _get_embedder(self) -> Any:
        """Lazy load the sentence transformer for semantic matching."""
        if self._embedder is None:
            try:
                from sentence_transformers import SentenceTransformer

                self._embedder = SentenceTransformer("all-MiniLM-L6-v2")
            except ImportError:
                raise ImportError(
                    "sentence-transformers is required for semantic matching. "
                    "Install with: pip install sentence-transformers"
                )
        return self._embedder

    def evaluate(
        self,
        prompt: str,
        response: str,
        expected: Optional[str] = None,
        expected_facts: Optional[list[str]] = None,
        **kwargs: Any,
    ) -> EvalResult:
        """
        Evaluate the accuracy of an LLM response.

        Args:
            prompt: The input prompt
            response: The LLM response to evaluate
            expected: Expected exact answer (for exact_match mode)
            expected_facts: List of facts that should be present (for contains mode)
            **kwargs: Additional arguments

        Returns:
            EvalResult with accuracy score and details
        """
        if self.mode == "exact_match":
            return self._evaluate_exact_match(prompt, response, expected)
        elif self.mode == "contains":
            return self._evaluate_contains(prompt, response, expected_facts or [])
        elif self.mode == "semantic":
            return self._evaluate_semantic(prompt, response, expected)
        else:
            return self._create_result(
                score=0.0,
                status=EvalStatus.ERROR,
                message=f"Unknown accuracy mode: {self.mode}",
            )

    def _normalize(self, text: str) -> str:
        """Normalize text for comparison."""
        if not self.case_sensitive:
            return text.lower().strip()
        return text.strip()

    def _evaluate_exact_match(
        self, prompt: str, response: str, expected: Optional[str]
    ) -> EvalResult:
        """Evaluate using exact string matching."""
        if expected is None:
            return self._create_result(
                score=0.0,
                status=EvalStatus.ERROR,
                message="No expected answer provided for exact_match mode",
            )

        normalized_response = self._normalize(response)
        normalized_expected = self._normalize(expected)

        if normalized_response == normalized_expected:
            return self._create_result(
                score=1.0,
                status=EvalStatus.PASSED,
                message="Response exactly matches expected answer",
                details={"expected": expected, "response": response},
            )
        else:
            return self._create_result(
                score=0.0,
                status=EvalStatus.FAILED,
                message="Response does not match expected answer",
                details={"expected": expected, "response": response},
            )

    def _evaluate_contains(
        self, prompt: str, response: str, expected_facts: list[str]
    ) -> EvalResult:
        """Evaluate by checking if response contains expected facts."""
        if not expected_facts:
            return self._create_result(
                score=0.0,
                status=EvalStatus.ERROR,
                message="No expected facts provided for contains mode",
            )

        normalized_response = self._normalize(response)
        found_facts = []
        missing_facts = []

        for fact in expected_facts:
            normalized_fact = self._normalize(fact)
            if normalized_fact in normalized_response:
                found_facts.append(fact)
            else:
                missing_facts.append(fact)

        score = len(found_facts) / len(expected_facts)

        if score == 1.0:
            status = EvalStatus.PASSED
            message = f"All {len(expected_facts)} expected facts found"
        elif score >= 0.5:
            status = EvalStatus.WARNING
            message = f"Found {len(found_facts)}/{len(expected_facts)} expected facts"
        else:
            status = EvalStatus.FAILED
            message = f"Only found {len(found_facts)}/{len(expected_facts)} expected facts"

        return self._create_result(
            score=score,
            status=status,
            message=message,
            details={
                "found_facts": found_facts,
                "missing_facts": missing_facts,
                "total_expected": len(expected_facts),
            },
        )

    def _evaluate_semantic(
        self, prompt: str, response: str, expected: Optional[str]
    ) -> EvalResult:
        """Evaluate using semantic similarity."""
        if expected is None:
            return self._create_result(
                score=0.0,
                status=EvalStatus.ERROR,
                message="No expected answer provided for semantic mode",
            )

        try:
            embedder = self._get_embedder()
            from sklearn.metrics.pairwise import cosine_similarity

            response_embedding = embedder.encode([response])
            expected_embedding = embedder.encode([expected])

            similarity = cosine_similarity(response_embedding, expected_embedding)[0][0]
            score = float(similarity)

            if score >= self.similarity_threshold:
                status = EvalStatus.PASSED
                message = f"Semantic similarity {score:.2%} meets threshold {self.similarity_threshold:.2%}"
            elif score >= self.similarity_threshold * 0.8:
                status = EvalStatus.WARNING
                message = f"Semantic similarity {score:.2%} is close to threshold {self.similarity_threshold:.2%}"
            else:
                status = EvalStatus.FAILED
                message = f"Semantic similarity {score:.2%} below threshold {self.similarity_threshold:.2%}"

            return self._create_result(
                score=score,
                status=status,
                message=message,
                details={
                    "similarity": score,
                    "threshold": self.similarity_threshold,
                    "expected": expected,
                    "response": response[:500],  # Truncate for details
                },
            )

        except Exception as e:
            return self._create_result(
                score=0.0,
                status=EvalStatus.ERROR,
                message=f"Semantic evaluation failed: {str(e)}",
            )
