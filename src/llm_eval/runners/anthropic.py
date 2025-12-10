"""
Anthropic runner for Claude API inference.

Supports running evaluations against Anthropic's Claude models.
"""

import os
from typing import Any, Optional

from llm_eval.runners.base import BaseRunner, RunResult


class AnthropicRunner(BaseRunner):
    """
    Runner for Anthropic Claude API inference.

    Supports Claude 3.5 Sonnet, Claude 3 Opus, Claude 3 Haiku and other Claude models.

    Example:
        >>> runner = AnthropicRunner(model="claude-3-5-sonnet-20241022")
        >>> result = runner.run("What is the capital of France?")
        >>> print(result.response)
    """

    def __init__(
        self,
        model: str = "claude-3-5-sonnet-20241022",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        timeout: float = 60.0,
    ):
        """
        Initialize the Anthropic runner.

        Args:
            model: Claude model name
            api_key: API key (defaults to ANTHROPIC_API_KEY env var)
            base_url: Optional custom base URL
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            timeout: Request timeout in seconds
        """
        super().__init__(model, temperature, max_tokens, timeout)
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        self.base_url = base_url
        self._client = None

    def _get_client(self) -> Any:
        """Lazy load the Anthropic client."""
        if self._client is None:
            try:
                from anthropic import Anthropic

                kwargs = {}
                if self.api_key:
                    kwargs["api_key"] = self.api_key
                if self.base_url:
                    kwargs["base_url"] = self.base_url

                self._client = Anthropic(**kwargs, timeout=self.timeout)

            except ImportError:
                raise ImportError(
                    "Anthropic library required. Install with: pip install anthropic"
                )

        return self._client

    def run(self, prompt: str, **kwargs: Any) -> RunResult:
        """
        Run a prompt through Claude.

        Args:
            prompt: The prompt text
            **kwargs: Additional arguments for the API

        Returns:
            RunResult with response and metrics
        """
        messages = [{"role": "user", "content": prompt}]
        return self.run_chat(messages, **kwargs)

    def run_chat(
        self,
        messages: list[dict[str, str]],
        system: Optional[str] = None,
        **kwargs: Any,
    ) -> RunResult:
        """
        Run a chat conversation through Claude.

        Args:
            messages: List of chat messages
            system: Optional system prompt
            **kwargs: Additional API arguments

        Returns:
            RunResult with response and metrics
        """
        if not self.api_key:
            return RunResult(
                response="",
                model=self.model,
                error="No Anthropic API key provided. Set ANTHROPIC_API_KEY environment variable.",
            )

        try:
            client = self._get_client()

            # Build request arguments
            request_kwargs = {
                "model": kwargs.get("model", self.model),
                "messages": messages,
                "max_tokens": kwargs.get("max_tokens", self.max_tokens),
                "temperature": kwargs.get("temperature", self.temperature),
            }

            if system:
                request_kwargs["system"] = system

            # Make API call
            response, latency_ms = self._measure_latency(
                lambda: client.messages.create(**request_kwargs)
            )

            # Extract response content
            content = ""
            for block in response.content:
                if hasattr(block, "text"):
                    content += block.text

            # Extract usage
            usage = response.usage
            prompt_tokens = usage.input_tokens if usage else 0
            completion_tokens = usage.output_tokens if usage else 0

            return RunResult(
                response=content,
                model=response.model,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
                latency_ms=latency_ms,
                finish_reason=response.stop_reason or "stop",
                metadata={
                    "id": response.id,
                    "type": response.type,
                },
            )

        except Exception as e:
            error_msg = str(e)
            if "api_key" in error_msg.lower() or "authentication" in error_msg.lower():
                error_msg = "Invalid or missing Anthropic API key"
            elif "rate_limit" in error_msg.lower():
                error_msg = "Anthropic rate limit exceeded"

            return RunResult(
                response="",
                model=self.model,
                error=f"Anthropic API error: {error_msg}",
            )

    def run_with_tools(
        self,
        messages: list[dict[str, str]],
        tools: list[dict[str, Any]],
        system: Optional[str] = None,
        **kwargs: Any,
    ) -> RunResult:
        """
        Run a conversation with tool use.

        Args:
            messages: List of chat messages
            tools: List of tool definitions
            system: Optional system prompt
            **kwargs: Additional API arguments

        Returns:
            RunResult with response (may include tool calls)
        """
        if not self.api_key:
            return RunResult(
                response="",
                model=self.model,
                error="No Anthropic API key provided",
            )

        try:
            client = self._get_client()

            request_kwargs = {
                "model": kwargs.get("model", self.model),
                "messages": messages,
                "max_tokens": kwargs.get("max_tokens", self.max_tokens),
                "temperature": kwargs.get("temperature", self.temperature),
                "tools": tools,
            }

            if system:
                request_kwargs["system"] = system

            response, latency_ms = self._measure_latency(
                lambda: client.messages.create(**request_kwargs)
            )

            # Extract content (may be text or tool_use)
            content_parts = []
            tool_calls = []

            for block in response.content:
                if hasattr(block, "text"):
                    content_parts.append(block.text)
                elif block.type == "tool_use":
                    tool_calls.append({
                        "id": block.id,
                        "name": block.name,
                        "input": block.input,
                    })

            usage = response.usage

            return RunResult(
                response="\n".join(content_parts),
                model=response.model,
                prompt_tokens=usage.input_tokens if usage else 0,
                completion_tokens=usage.output_tokens if usage else 0,
                total_tokens=(usage.input_tokens + usage.output_tokens) if usage else 0,
                latency_ms=latency_ms,
                finish_reason=response.stop_reason or "stop",
                metadata={
                    "id": response.id,
                    "tool_calls": tool_calls,
                },
            )

        except Exception as e:
            return RunResult(
                response="",
                model=self.model,
                error=f"Anthropic API error: {str(e)}",
            )

    def count_tokens(self, text: str) -> int:
        """
        Estimate token count for Claude.

        Uses a simple heuristic. For precise counts, use the API's
        token counting endpoint.
        """
        # Claude uses roughly 4 characters per token for English
        return len(text) // 4

    def list_models(self) -> list[str]:
        """List commonly used Claude models."""
        return [
            "claude-3-5-sonnet-20241022",
            "claude-3-opus-20240229",
            "claude-3-sonnet-20240229",
            "claude-3-haiku-20240307",
        ]
