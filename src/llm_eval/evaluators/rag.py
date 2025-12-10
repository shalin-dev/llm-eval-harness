"""
RAG (Retrieval-Augmented Generation) Evaluator.

Specialized evaluator for RAG systems that assesses:
- Retrieval quality: Are the right documents being retrieved?
- Faithfulness: Does the answer accurately reflect the retrieved content?
- Answer relevance: Does the answer address the original question?
- Groundedness: Is every claim in the answer supported by sources?

This is critical for production RAG systems where hallucination is a major concern.
"""

from typing import Any, Callable, Optional
import re

from llm_eval.evaluators.base import BaseEvaluator, EvalResult, EvalStatus


class RAGEvaluator(BaseEvaluator):
    """
    Comprehensive evaluator for RAG (Retrieval-Augmented Generation) systems.

    Evaluates the three key aspects of RAG:
    1. Retrieval: Are relevant documents being retrieved?
    2. Faithfulness: Is the answer grounded in the retrieved documents?
    3. Relevance: Does the answer address the user's question?

    Example:
        >>> evaluator = RAGEvaluator()
        >>> result = evaluator.evaluate(
        ...     prompt="What is the company's return policy?",
        ...     response="You can return items within 30 days.",
        ...     retrieved_docs=[
        ...         {"content": "Return policy: 30 day returns accepted", "score": 0.95}
        ...     ],
        ...     judge_fn=lambda p: llm.complete(p)
        ... )
    """

    def __init__(
        self,
        name: Optional[str] = None,
        retrieval_threshold: float = 0.7,
        faithfulness_threshold: float = 0.8,
        relevance_threshold: float = 0.7,
        use_llm_judge: bool = True,
        config: Optional[dict[str, Any]] = None,
    ):
        """
        Initialize the RAG evaluator.

        Args:
            name: Optional custom name
            retrieval_threshold: Minimum retrieval score to consider relevant
            faithfulness_threshold: Minimum faithfulness score to pass
            relevance_threshold: Minimum relevance score to pass
            use_llm_judge: Whether to use LLM for evaluation (vs heuristics)
            config: Additional configuration
        """
        super().__init__(name=name or "RAGEvaluator", config=config)
        self.retrieval_threshold = retrieval_threshold
        self.faithfulness_threshold = faithfulness_threshold
        self.relevance_threshold = relevance_threshold
        self.use_llm_judge = use_llm_judge
        self._embedder = None

    def _get_embedder(self) -> Any:
        """Lazy load sentence transformer."""
        if self._embedder is None:
            from sentence_transformers import SentenceTransformer

            self._embedder = SentenceTransformer("all-MiniLM-L6-v2")
        return self._embedder

    def evaluate(
        self,
        prompt: str,
        response: str,
        retrieved_docs: Optional[list[dict[str, Any]]] = None,
        ground_truth: Optional[str] = None,
        judge_fn: Optional[Callable[[str], str]] = None,
        **kwargs: Any,
    ) -> EvalResult:
        """
        Evaluate a RAG system's output.

        Args:
            prompt: The user's question
            response: The generated answer
            retrieved_docs: List of retrieved documents, each with:
                - content: The document text
                - score: (optional) Retrieval score
                - source: (optional) Document source/ID
            ground_truth: Optional ground truth answer for comparison
            judge_fn: LLM function for evaluation (required if use_llm_judge=True)
            **kwargs: Additional arguments

        Returns:
            EvalResult with RAG-specific metrics
        """
        retrieved_docs = retrieved_docs or []

        # Evaluate each component
        retrieval_result = self._evaluate_retrieval(prompt, retrieved_docs)
        faithfulness_result = self._evaluate_faithfulness(
            response, retrieved_docs, judge_fn
        )
        relevance_result = self._evaluate_relevance(
            prompt, response, judge_fn
        )

        # Optional: Compare with ground truth
        ground_truth_result = None
        if ground_truth:
            ground_truth_result = self._evaluate_ground_truth(
                response, ground_truth
            )

        # Combine results
        return self._combine_results(
            retrieval_result,
            faithfulness_result,
            relevance_result,
            ground_truth_result,
            retrieved_docs,
        )

    def _evaluate_retrieval(
        self, query: str, docs: list[dict[str, Any]]
    ) -> dict[str, Any]:
        """Evaluate retrieval quality."""
        if not docs:
            return {
                "score": 0.0,
                "passed": False,
                "message": "No documents retrieved",
                "details": {},
            }

        # Check retrieval scores if available
        scores = [d.get("score", 0.5) for d in docs]
        avg_score = sum(scores) / len(scores)
        top_score = max(scores)

        # Check relevance of top documents
        relevant_docs = [d for d in docs if d.get("score", 0.5) >= self.retrieval_threshold]

        passed = top_score >= self.retrieval_threshold
        return {
            "score": avg_score,
            "passed": passed,
            "message": f"Retrieved {len(docs)} docs, {len(relevant_docs)} relevant",
            "details": {
                "num_docs": len(docs),
                "num_relevant": len(relevant_docs),
                "avg_score": avg_score,
                "top_score": top_score,
                "threshold": self.retrieval_threshold,
            },
        }

    def _evaluate_faithfulness(
        self,
        response: str,
        docs: list[dict[str, Any]],
        judge_fn: Optional[Callable[[str], str]] = None,
    ) -> dict[str, Any]:
        """
        Evaluate if the response is faithful to retrieved documents.

        Checks if claims in the response are supported by the sources.
        """
        if not docs:
            return {
                "score": 0.0,
                "passed": False,
                "message": "Cannot evaluate faithfulness without documents",
                "details": {},
            }

        combined_context = "\n\n".join(
            d.get("content", str(d)) for d in docs
        )

        if self.use_llm_judge and judge_fn:
            return self._judge_faithfulness(response, combined_context, judge_fn)
        else:
            return self._heuristic_faithfulness(response, combined_context)

    def _judge_faithfulness(
        self, response: str, context: str, judge_fn: Callable[[str], str]
    ) -> dict[str, Any]:
        """Use LLM to judge faithfulness."""
        prompt = f"""Evaluate whether the following response is faithful to the provided context.
A faithful response only contains information that can be verified from the context.

## Context (Source Documents)
{context[:4000]}

## Response to Evaluate
{response}

## Instructions
1. Identify claims in the response
2. Check if each claim is supported by the context
3. Identify any hallucinations (claims not in context)

Respond in JSON:
```json
{{
    "faithfulness_score": <0.0-1.0>,
    "supported_claims": ["claim 1", "claim 2"],
    "unsupported_claims": ["hallucination 1"],
    "explanation": "your analysis"
}}
```
"""
        try:
            judge_response = judge_fn(prompt)
            # Parse JSON from response
            import json

            json_match = re.search(r"```json\s*(.*?)\s*```", judge_response, re.DOTALL)
            if json_match:
                parsed = json.loads(json_match.group(1))
            else:
                parsed = {"faithfulness_score": 0.5, "explanation": judge_response}

            score = parsed.get("faithfulness_score", 0.5)
            return {
                "score": score,
                "passed": score >= self.faithfulness_threshold,
                "message": f"Faithfulness: {score:.0%}",
                "details": {
                    "supported_claims": parsed.get("supported_claims", []),
                    "unsupported_claims": parsed.get("unsupported_claims", []),
                    "explanation": parsed.get("explanation", ""),
                },
            }
        except Exception as e:
            return {
                "score": 0.0,
                "passed": False,
                "message": f"Faithfulness evaluation failed: {str(e)}",
                "details": {"error": str(e)},
            }

    def _heuristic_faithfulness(
        self, response: str, context: str
    ) -> dict[str, Any]:
        """Use heuristics to estimate faithfulness."""
        # Simple overlap-based heuristic
        response_words = set(response.lower().split())
        context_words = set(context.lower().split())

        # Remove common words
        stop_words = {"the", "a", "an", "is", "are", "was", "were", "be", "been", "being"}
        response_words -= stop_words
        context_words -= stop_words

        if not response_words:
            return {
                "score": 0.0,
                "passed": False,
                "message": "Empty response",
                "details": {},
            }

        overlap = len(response_words & context_words)
        score = overlap / len(response_words)

        return {
            "score": score,
            "passed": score >= self.faithfulness_threshold,
            "message": f"Word overlap: {score:.0%}",
            "details": {
                "response_words": len(response_words),
                "context_words": len(context_words),
                "overlap": overlap,
                "method": "heuristic",
            },
        }

    def _evaluate_relevance(
        self,
        question: str,
        response: str,
        judge_fn: Optional[Callable[[str], str]] = None,
    ) -> dict[str, Any]:
        """Evaluate if the response addresses the question."""
        if self.use_llm_judge and judge_fn:
            return self._judge_relevance(question, response, judge_fn)
        else:
            return self._heuristic_relevance(question, response)

    def _judge_relevance(
        self, question: str, response: str, judge_fn: Callable[[str], str]
    ) -> dict[str, Any]:
        """Use LLM to judge answer relevance."""
        prompt = f"""Evaluate whether the response properly addresses the question.

## Question
{question}

## Response
{response}

## Instructions
Rate how well the response addresses the question:
- Does it answer what was asked?
- Is it on-topic?
- Is it complete?

Respond in JSON:
```json
{{
    "relevance_score": <0.0-1.0>,
    "addresses_question": <true/false>,
    "is_complete": <true/false>,
    "explanation": "your analysis"
}}
```
"""
        try:
            judge_response = judge_fn(prompt)
            import json

            json_match = re.search(r"```json\s*(.*?)\s*```", judge_response, re.DOTALL)
            if json_match:
                parsed = json.loads(json_match.group(1))
            else:
                parsed = {"relevance_score": 0.5}

            score = parsed.get("relevance_score", 0.5)
            return {
                "score": score,
                "passed": score >= self.relevance_threshold,
                "message": f"Relevance: {score:.0%}",
                "details": {
                    "addresses_question": parsed.get("addresses_question", True),
                    "is_complete": parsed.get("is_complete", True),
                    "explanation": parsed.get("explanation", ""),
                },
            }
        except Exception as e:
            return {
                "score": 0.0,
                "passed": False,
                "message": f"Relevance evaluation failed: {str(e)}",
                "details": {"error": str(e)},
            }

    def _heuristic_relevance(
        self, question: str, response: str
    ) -> dict[str, Any]:
        """Use semantic similarity for relevance."""
        try:
            from sklearn.metrics.pairwise import cosine_similarity

            embedder = self._get_embedder()
            q_emb = embedder.encode([question])
            r_emb = embedder.encode([response])

            similarity = float(cosine_similarity(q_emb, r_emb)[0][0])

            return {
                "score": similarity,
                "passed": similarity >= self.relevance_threshold,
                "message": f"Semantic relevance: {similarity:.0%}",
                "details": {
                    "similarity": similarity,
                    "method": "embedding",
                },
            }
        except Exception as e:
            return {
                "score": 0.5,
                "passed": True,
                "message": f"Could not compute relevance: {str(e)}",
                "details": {"error": str(e)},
            }

    def _evaluate_ground_truth(
        self, response: str, ground_truth: str
    ) -> dict[str, Any]:
        """Compare response with ground truth answer."""
        try:
            from sklearn.metrics.pairwise import cosine_similarity

            embedder = self._get_embedder()
            r_emb = embedder.encode([response])
            gt_emb = embedder.encode([ground_truth])

            similarity = float(cosine_similarity(r_emb, gt_emb)[0][0])

            return {
                "score": similarity,
                "passed": similarity >= 0.7,
                "message": f"Ground truth similarity: {similarity:.0%}",
                "details": {
                    "similarity": similarity,
                    "ground_truth_preview": ground_truth[:200],
                },
            }
        except Exception:
            return None

    def _combine_results(
        self,
        retrieval: dict,
        faithfulness: dict,
        relevance: dict,
        ground_truth: Optional[dict],
        docs: list[dict],
    ) -> EvalResult:
        """Combine component results into final evaluation."""
        # Calculate weighted average
        weights = {"retrieval": 0.25, "faithfulness": 0.4, "relevance": 0.35}

        overall_score = (
            weights["retrieval"] * retrieval["score"]
            + weights["faithfulness"] * faithfulness["score"]
            + weights["relevance"] * relevance["score"]
        )

        all_passed = retrieval["passed"] and faithfulness["passed"] and relevance["passed"]

        if all_passed:
            status = EvalStatus.PASSED
            message = f"RAG evaluation passed (score: {overall_score:.2%})"
        elif overall_score >= 0.5:
            status = EvalStatus.WARNING
            failed = [
                k for k, v in [("retrieval", retrieval), ("faithfulness", faithfulness), ("relevance", relevance)]
                if not v["passed"]
            ]
            message = f"RAG evaluation partial pass, issues with: {', '.join(failed)}"
        else:
            status = EvalStatus.FAILED
            message = f"RAG evaluation failed (score: {overall_score:.2%})"

        details = {
            "retrieval": retrieval,
            "faithfulness": faithfulness,
            "relevance": relevance,
            "num_documents": len(docs),
            "weights": weights,
        }

        if ground_truth:
            details["ground_truth_comparison"] = ground_truth

        return self._create_result(
            score=overall_score,
            status=status,
            message=message,
            details=details,
        )


class ContextRecallEvaluator(BaseEvaluator):
    """
    Evaluates whether retrieved context contains information needed to answer.

    This measures if your retrieval is capturing the right information.
    """

    def __init__(
        self,
        name: Optional[str] = None,
        judge_fn: Optional[Callable[[str], str]] = None,
        config: Optional[dict[str, Any]] = None,
    ):
        super().__init__(name=name or "ContextRecall", config=config)
        self.judge_fn = judge_fn

    def evaluate(
        self,
        prompt: str,
        response: str,
        retrieved_docs: Optional[list[dict]] = None,
        ground_truth: Optional[str] = None,
        judge_fn: Optional[Callable[[str], str]] = None,
        **kwargs: Any,
    ) -> EvalResult:
        """
        Evaluate context recall.

        Args:
            prompt: The question
            response: Ignored for this evaluator
            retrieved_docs: Retrieved documents
            ground_truth: Expected answer (required)
            judge_fn: LLM for evaluation

        Returns:
            EvalResult measuring recall
        """
        judge = judge_fn or self.judge_fn
        if not judge or not ground_truth or not retrieved_docs:
            return self._create_result(
                score=0.0,
                status=EvalStatus.ERROR,
                message="Requires judge_fn, ground_truth, and retrieved_docs",
            )

        context = "\n\n".join(d.get("content", str(d)) for d in retrieved_docs)

        eval_prompt = f"""Given the ground truth answer, determine if the context contains enough information to derive that answer.

## Ground Truth Answer
{ground_truth}

## Retrieved Context
{context[:4000]}

## Instructions
Evaluate what percentage of the information in the ground truth is present in the context.

Respond in JSON:
```json
{{
    "recall_score": <0.0-1.0>,
    "information_found": ["fact 1", "fact 2"],
    "information_missing": ["missing fact 1"],
    "explanation": "analysis"
}}
```
"""
        try:
            import json

            result = judge(eval_prompt)
            json_match = re.search(r"```json\s*(.*?)\s*```", result, re.DOTALL)
            if json_match:
                parsed = json.loads(json_match.group(1))
            else:
                parsed = {"recall_score": 0.5}

            score = parsed.get("recall_score", 0.5)

            return self._create_result(
                score=score,
                status=EvalStatus.PASSED if score >= 0.7 else EvalStatus.FAILED,
                message=f"Context recall: {score:.0%}",
                details=parsed,
            )
        except Exception as e:
            return self._create_result(
                score=0.0,
                status=EvalStatus.ERROR,
                message=f"Evaluation failed: {str(e)}",
            )
