"""
Cost evaluator for token usage and cost estimation.

Tracks token consumption and estimates costs across different models and providers.
Essential for production AI systems where cost management is critical.
"""

from dataclasses import dataclass
from typing import Any, Optional

from llm_eval.evaluators.base import BaseEvaluator, EvalResult, EvalStatus


@dataclass
class TokenUsage:
    """Token usage breakdown."""

    prompt_tokens: int
    completion_tokens: int
    total_tokens: int

    def to_dict(self) -> dict[str, int]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
        }


@dataclass
class CostEstimate:
    """Cost estimate breakdown."""

    prompt_cost: float
    completion_cost: float
    total_cost: float
    currency: str = "USD"

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt_cost": self.prompt_cost,
            "completion_cost": self.completion_cost,
            "total_cost": self.total_cost,
            "currency": self.currency,
        }


# Pricing per 1M tokens (as of early 2024)
# Format: (input_price_per_1m, output_price_per_1m)
MODEL_PRICING = {
    # OpenAI
    "gpt-4o": (5.0, 15.0),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4-turbo": (10.0, 30.0),
    "gpt-4": (30.0, 60.0),
    "gpt-3.5-turbo": (0.50, 1.50),
    # Anthropic
    "claude-3-opus": (15.0, 75.0),
    "claude-3-sonnet": (3.0, 15.0),
    "claude-3-haiku": (0.25, 1.25),
    "claude-3.5-sonnet": (3.0, 15.0),
    # Local models (free, but track what it WOULD cost)
    "llama3.2": (0.0, 0.0),
    "llama3.1": (0.0, 0.0),
    "mistral": (0.0, 0.0),
    "mixtral": (0.0, 0.0),
    "qwen2.5": (0.0, 0.0),
    "phi3": (0.0, 0.0),
    # Ollama models (free)
    "ollama/llama3.2": (0.0, 0.0),
    "ollama/llama3.1": (0.0, 0.0),
    "ollama/mistral": (0.0, 0.0),
    "ollama/mixtral": (0.0, 0.0),
}

# Estimated equivalent cloud pricing for local models
# (what it would cost if running on API)
LOCAL_MODEL_CLOUD_EQUIVALENT = {
    "llama3.2": ("gpt-3.5-turbo", 0.3),  # (equivalent model, cost multiplier)
    "llama3.1": ("gpt-4o-mini", 0.5),
    "mistral": ("gpt-3.5-turbo", 0.25),
    "mixtral": ("gpt-4o-mini", 0.4),
}


class CostEvaluator(BaseEvaluator):
    """
    Evaluator for tracking and evaluating token usage and costs.

    Supports:
    - Actual cost calculation for API models
    - Hypothetical cost estimation for local models
    - Cost threshold enforcement
    - Per-token analysis

    Example:
        >>> evaluator = CostEvaluator(
        ...     max_cost_per_request=0.01,  # $0.01 per request
        ...     model="gpt-4o"
        ... )
        >>> result = evaluator.evaluate(
        ...     prompt="Explain machine learning",
        ...     response="Machine learning is...",
        ...     prompt_tokens=10,
        ...     completion_tokens=150
        ... )
    """

    def __init__(
        self,
        name: Optional[str] = None,
        model: Optional[str] = None,
        max_cost_per_request: Optional[float] = None,
        max_tokens_per_request: Optional[int] = None,
        estimate_local_costs: bool = True,
        custom_pricing: Optional[dict[str, tuple[float, float]]] = None,
        config: Optional[dict[str, Any]] = None,
    ):
        """
        Initialize the cost evaluator.

        Args:
            name: Optional custom name
            model: Model identifier for cost lookup
            max_cost_per_request: Maximum acceptable cost per request (USD)
            max_tokens_per_request: Maximum acceptable tokens per request
            estimate_local_costs: Whether to estimate cloud-equivalent costs for local models
            custom_pricing: Custom pricing dict {model: (input_per_1m, output_per_1m)}
            config: Additional configuration
        """
        super().__init__(name=name, config=config)
        self.model = model
        self.max_cost_per_request = max_cost_per_request
        self.max_tokens_per_request = max_tokens_per_request
        self.estimate_local_costs = estimate_local_costs
        self.pricing = {**MODEL_PRICING, **(custom_pricing or {})}

    def evaluate(
        self,
        prompt: str,
        response: str,
        prompt_tokens: Optional[int] = None,
        completion_tokens: Optional[int] = None,
        model: Optional[str] = None,
        **kwargs: Any,
    ) -> EvalResult:
        """
        Evaluate cost and token usage.

        Args:
            prompt: The input prompt
            response: The LLM response
            prompt_tokens: Number of tokens in prompt (estimated if not provided)
            completion_tokens: Number of tokens in completion (estimated if not provided)
            model: Model to use for pricing (overrides init)
            **kwargs: Additional arguments

        Returns:
            EvalResult with cost analysis
        """
        model_id = model or self.model

        # Estimate tokens if not provided
        if prompt_tokens is None:
            prompt_tokens = self._estimate_tokens(prompt)
        if completion_tokens is None:
            completion_tokens = self._estimate_tokens(response)

        usage = TokenUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        )

        # Calculate cost
        cost = self._calculate_cost(usage, model_id)
        cloud_equivalent_cost = None

        # For local models, also calculate cloud equivalent
        if self.estimate_local_costs and model_id and self._is_local_model(model_id):
            cloud_equivalent_cost = self._estimate_cloud_equivalent(usage, model_id)

        return self._evaluate_costs(usage, cost, cloud_equivalent_cost, model_id)

    def _estimate_tokens(self, text: str) -> int:
        """
        Estimate token count from text.

        Uses a simple heuristic: ~4 characters per token for English.
        For production, use the actual tokenizer.
        """
        # Simple estimation: ~4 chars per token
        return max(1, len(text) // 4)

    def _is_local_model(self, model: str) -> bool:
        """Check if model is a local/free model."""
        local_prefixes = ["ollama/", "llama", "mistral", "mixtral", "qwen", "phi"]
        model_lower = model.lower()
        return any(model_lower.startswith(p) or p in model_lower for p in local_prefixes)

    def _get_pricing(self, model: Optional[str]) -> tuple[float, float]:
        """Get pricing for a model (input_per_1m, output_per_1m)."""
        if not model:
            return (0.0, 0.0)

        # Try exact match
        if model in self.pricing:
            return self.pricing[model]

        # Try lowercase
        model_lower = model.lower()
        if model_lower in self.pricing:
            return self.pricing[model_lower]

        # Try partial match
        for key, pricing in self.pricing.items():
            if key.lower() in model_lower or model_lower in key.lower():
                return pricing

        # Default to zero for unknown models
        return (0.0, 0.0)

    def _calculate_cost(
        self, usage: TokenUsage, model: Optional[str]
    ) -> CostEstimate:
        """Calculate cost based on token usage and model pricing."""
        input_price, output_price = self._get_pricing(model)

        prompt_cost = (usage.prompt_tokens / 1_000_000) * input_price
        completion_cost = (usage.completion_tokens / 1_000_000) * output_price

        return CostEstimate(
            prompt_cost=prompt_cost,
            completion_cost=completion_cost,
            total_cost=prompt_cost + completion_cost,
        )

    def _estimate_cloud_equivalent(
        self, usage: TokenUsage, model: str
    ) -> Optional[CostEstimate]:
        """Estimate what this would cost on equivalent cloud API."""
        model_lower = model.lower().replace("ollama/", "")

        for local_name, (equivalent, multiplier) in LOCAL_MODEL_CLOUD_EQUIVALENT.items():
            if local_name in model_lower:
                base_cost = self._calculate_cost(usage, equivalent)
                return CostEstimate(
                    prompt_cost=base_cost.prompt_cost * multiplier,
                    completion_cost=base_cost.completion_cost * multiplier,
                    total_cost=base_cost.total_cost * multiplier,
                )

        # Default: estimate as GPT-3.5 equivalent at 25% cost
        base_cost = self._calculate_cost(usage, "gpt-3.5-turbo")
        return CostEstimate(
            prompt_cost=base_cost.prompt_cost * 0.25,
            completion_cost=base_cost.completion_cost * 0.25,
            total_cost=base_cost.total_cost * 0.25,
        )

    def _evaluate_costs(
        self,
        usage: TokenUsage,
        cost: CostEstimate,
        cloud_equivalent: Optional[CostEstimate],
        model: Optional[str],
    ) -> EvalResult:
        """Evaluate costs against thresholds."""
        violations = []
        score = 1.0

        # Check cost threshold
        if self.max_cost_per_request is not None:
            if cost.total_cost > self.max_cost_per_request:
                violations.append(
                    f"Cost ${cost.total_cost:.6f} exceeds ${self.max_cost_per_request:.6f}"
                )
                score *= 0.5

        # Check token threshold
        if self.max_tokens_per_request is not None:
            if usage.total_tokens > self.max_tokens_per_request:
                violations.append(
                    f"Tokens {usage.total_tokens} exceeds {self.max_tokens_per_request}"
                )
                score *= 0.5

        if violations:
            status = EvalStatus.FAILED
            message = "; ".join(violations)
        else:
            status = EvalStatus.PASSED
            message = f"Cost: ${cost.total_cost:.6f}, Tokens: {usage.total_tokens}"

        details = {
            "model": model,
            "usage": usage.to_dict(),
            "cost": cost.to_dict(),
            "thresholds": {
                "max_cost": self.max_cost_per_request,
                "max_tokens": self.max_tokens_per_request,
            },
        }

        if cloud_equivalent:
            details["cloud_equivalent_cost"] = cloud_equivalent.to_dict()
            details["savings_vs_cloud"] = f"${cloud_equivalent.total_cost - cost.total_cost:.6f}"

        return self._create_result(
            score=score,
            status=status,
            message=message,
            details=details,
        )


class CostAggregator:
    """
    Aggregates costs across multiple requests for reporting.

    Useful for tracking total costs over an evaluation run or time period.
    """

    def __init__(self) -> None:
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.total_cost = 0.0
        self.request_count = 0
        self.costs_by_model: dict[str, float] = {}

    def add(
        self,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        cost: float,
    ) -> None:
        """Add a request's costs to the aggregator."""
        self.total_prompt_tokens += prompt_tokens
        self.total_completion_tokens += completion_tokens
        self.total_cost += cost
        self.request_count += 1

        if model not in self.costs_by_model:
            self.costs_by_model[model] = 0.0
        self.costs_by_model[model] += cost

    def to_dict(self) -> dict[str, Any]:
        """Export aggregated stats."""
        return {
            "total_requests": self.request_count,
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_completion_tokens": self.total_completion_tokens,
            "total_tokens": self.total_prompt_tokens + self.total_completion_tokens,
            "total_cost_usd": self.total_cost,
            "avg_cost_per_request": (
                self.total_cost / self.request_count if self.request_count > 0 else 0
            ),
            "costs_by_model": self.costs_by_model,
        }
