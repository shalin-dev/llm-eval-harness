"""
OpenAI runner for cloud LLM inference.

Supports running evaluations against OpenAI's GPT models.
"""

import os
from typing import Any, Optional

from llm_eval.runners.base import BaseRunner, RunResult


class OpenAIRunner(BaseRunner):
    """
    Runner for OpenAI API inference.

    Supports GPT-4, GPT-4-turbo, GPT-3.5-turbo and other OpenAI models.

    Example:
        >>> runner = OpenAIRunner(model="gpt-4o-mini")
        >>> result = runner.run("What is the capital of France?")
        >>> print(result.response)
    """

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        timeout: float = 60.0,
        organization: Optional[str] = None,
    ):
        """
        Initialize the OpenAI runner.

        Args:
            model: OpenAI model name
            api_key: API key (defaults to OPENAI_API_KEY env var)
            base_url: Optional custom base URL (for compatible APIs)
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            timeout: Request timeout in seconds
            organization: Optional organization ID
        """
        super().__init__(model, temperature, max_tokens, timeout)
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self.base_url = base_url
        self.organization = organization
        self._client = None

    def _get_client(self) -> Any:
        """Lazy load the OpenAI client."""
        if self._client is None:
            try:
                from openai import OpenAI

                kwargs = {}
                if self.api_key:
                    kwargs["api_key"] = self.api_key
                if self.base_url:
                    kwargs["base_url"] = self.base_url
                if self.organization:
                    kwargs["organization"] = self.organization

                self._client = OpenAI(**kwargs, timeout=self.timeout)

            except ImportError:
                raise ImportError(
                    "OpenAI library required. Install with: pip install openai"
                )

        return self._client

    def run(self, prompt: str, **kwargs: Any) -> RunResult:
        """
        Run a prompt through OpenAI.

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
        Run a chat conversation through OpenAI.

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
                error="No OpenAI API key provided. Set OPENAI_API_KEY environment variable.",
            )

        try:
            client = self._get_client()

            # Add system message if provided
            all_messages = []
            if system:
                all_messages.append({"role": "system", "content": system})
            all_messages.extend(messages)

            # Make API call
            response, latency_ms = self._measure_latency(
                lambda: client.chat.completions.create(
                    model=kwargs.get("model", self.model),
                    messages=all_messages,
                    temperature=kwargs.get("temperature", self.temperature),
                    max_tokens=kwargs.get("max_tokens", self.max_tokens),
                )
            )

            # Extract response
            choice = response.choices[0]
            content = choice.message.content or ""

            # Extract usage
            usage = response.usage
            prompt_tokens = usage.prompt_tokens if usage else 0
            completion_tokens = usage.completion_tokens if usage else 0

            return RunResult(
                response=content,
                model=response.model,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
                latency_ms=latency_ms,
                finish_reason=choice.finish_reason or "stop",
                metadata={
                    "id": response.id,
                    "created": response.created,
                    "system_fingerprint": getattr(response, "system_fingerprint", None),
                },
            )

        except Exception as e:
            error_msg = str(e)
            if "api_key" in error_msg.lower():
                error_msg = "Invalid or missing OpenAI API key"
            elif "rate_limit" in error_msg.lower():
                error_msg = "OpenAI rate limit exceeded"

            return RunResult(
                response="",
                model=self.model,
                error=f"OpenAI API error: {error_msg}",
            )

    def run_batch(
        self,
        prompts: list[str],
        **kwargs: Any,
    ) -> list[RunResult]:
        """
        Run multiple prompts through OpenAI.

        Currently runs sequentially. For high-throughput,
        consider using async or the Batch API.
        """
        return [self.run(prompt, **kwargs) for prompt in prompts]

    def count_tokens(self, text: str) -> int:
        """
        Count tokens in text using tiktoken.

        Returns approximate count if tiktoken unavailable.
        """
        try:
            import tiktoken

            # Get encoding for model
            try:
                encoding = tiktoken.encoding_for_model(self.model)
            except KeyError:
                encoding = tiktoken.get_encoding("cl100k_base")

            return len(encoding.encode(text))

        except ImportError:
            # Fallback: estimate ~4 chars per token
            return len(text) // 4

    def list_models(self) -> list[str]:
        """List available OpenAI models."""
        try:
            client = self._get_client()
            models = client.models.list()
            return [m.id for m in models.data if "gpt" in m.id.lower()]
        except Exception:
            return []


class AzureOpenAIRunner(OpenAIRunner):
    """
    Runner for Azure OpenAI Service.

    Example:
        >>> runner = AzureOpenAIRunner(
        ...     deployment_name="my-gpt-4",
        ...     azure_endpoint="https://my-resource.openai.azure.com",
        ...     api_version="2024-02-15-preview"
        ... )
    """

    def __init__(
        self,
        deployment_name: str,
        azure_endpoint: Optional[str] = None,
        api_version: str = "2024-02-15-preview",
        api_key: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        timeout: float = 60.0,
    ):
        """
        Initialize Azure OpenAI runner.

        Args:
            deployment_name: Azure deployment name
            azure_endpoint: Azure OpenAI endpoint URL
            api_version: API version string
            api_key: API key (defaults to AZURE_OPENAI_API_KEY env var)
            temperature: Sampling temperature
            max_tokens: Maximum tokens
            timeout: Request timeout
        """
        super().__init__(
            model=deployment_name,
            api_key=api_key or os.environ.get("AZURE_OPENAI_API_KEY"),
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
        )
        self.deployment_name = deployment_name
        self.azure_endpoint = azure_endpoint or os.environ.get("AZURE_OPENAI_ENDPOINT")
        self.api_version = api_version

    def _get_client(self) -> Any:
        """Get Azure OpenAI client."""
        if self._client is None:
            try:
                from openai import AzureOpenAI

                self._client = AzureOpenAI(
                    api_key=self.api_key,
                    api_version=self.api_version,
                    azure_endpoint=self.azure_endpoint,
                    timeout=self.timeout,
                )

            except ImportError:
                raise ImportError(
                    "OpenAI library required. Install with: pip install openai"
                )

        return self._client
