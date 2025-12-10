"""
Base runner class for LLM providers.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional
import time


@dataclass
class RunResult:
    """
    Result of running a prompt through an LLM.

    Attributes:
        response: The generated response text
        model: Model identifier
        prompt_tokens: Number of tokens in the prompt
        completion_tokens: Number of tokens in the completion
        total_tokens: Total tokens used
        latency_ms: Response latency in milliseconds
        ttft_ms: Time to first token (for streaming)
        finish_reason: Why generation stopped
        metadata: Additional provider-specific metadata
    """

    response: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0
    ttft_ms: Optional[float] = None
    finish_reason: str = "stop"
    error: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=datetime.utcnow)

    @property
    def success(self) -> bool:
        return self.error is None

    def to_dict(self) -> dict[str, Any]:
        return {
            "response": self.response,
            "model": self.model,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "latency_ms": self.latency_ms,
            "ttft_ms": self.ttft_ms,
            "finish_reason": self.finish_reason,
            "error": self.error,
            "metadata": self.metadata,
            "timestamp": self.timestamp.isoformat(),
            "success": self.success,
        }


class BaseRunner(ABC):
    """
    Abstract base class for LLM runners.

    Runners handle communication with LLM providers and return
    standardized RunResult objects.
    """

    def __init__(
        self,
        model: str,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        timeout: float = 60.0,
    ):
        """
        Initialize the runner.

        Args:
            model: Model identifier
            temperature: Sampling temperature (0.0 = deterministic)
            max_tokens: Maximum tokens to generate
            timeout: Request timeout in seconds
        """
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout

    @abstractmethod
    def run(self, prompt: str, **kwargs: Any) -> RunResult:
        """
        Run a single prompt and return the result.

        Args:
            prompt: The prompt to send to the LLM
            **kwargs: Additional provider-specific arguments

        Returns:
            RunResult with response and metadata
        """
        pass

    @abstractmethod
    def run_chat(
        self,
        messages: list[dict[str, str]],
        **kwargs: Any,
    ) -> RunResult:
        """
        Run a chat conversation and return the result.

        Args:
            messages: List of chat messages with 'role' and 'content'
            **kwargs: Additional arguments

        Returns:
            RunResult with response and metadata
        """
        pass

    def run_batch(
        self,
        prompts: list[str],
        **kwargs: Any,
    ) -> list[RunResult]:
        """
        Run multiple prompts and return results.

        Default implementation runs sequentially.
        Override for concurrent execution.

        Args:
            prompts: List of prompts
            **kwargs: Additional arguments

        Returns:
            List of RunResults
        """
        return [self.run(prompt, **kwargs) for prompt in prompts]

    def _measure_latency(self, func: callable) -> tuple[Any, float]:
        """Helper to measure function execution time."""
        start = time.perf_counter()
        result = func()
        end = time.perf_counter()
        latency_ms = (end - start) * 1000
        return result, latency_ms

    def get_run_function(self) -> callable:
        """
        Return a callable function for running prompts.

        Useful for passing to evaluators that need a run function.
        """
        return lambda prompt: self.run(prompt).response
