"""
Ollama runner for local LLM inference.

Supports running evaluations against locally-hosted models via Ollama.
"""

from typing import Any, Optional
import httpx

from llm_eval.runners.base import BaseRunner, RunResult


class OllamaRunner(BaseRunner):
    """
    Runner for Ollama local LLM inference.

    Ollama provides an easy way to run open-source LLMs locally.
    This runner communicates with the Ollama API.

    Example:
        >>> runner = OllamaRunner(model="llama3.2")
        >>> result = runner.run("What is the capital of France?")
        >>> print(result.response)
    """

    DEFAULT_BASE_URL = "http://localhost:11434"

    def __init__(
        self,
        model: str = "llama3.2",
        base_url: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        timeout: float = 120.0,
        context_length: Optional[int] = None,
    ):
        """
        Initialize the Ollama runner.

        Args:
            model: Ollama model name (e.g., "llama3.2", "mistral", "mixtral")
            base_url: Ollama server URL (default: http://localhost:11434)
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            timeout: Request timeout in seconds
            context_length: Override default context length
        """
        super().__init__(model, temperature, max_tokens, timeout)
        self.base_url = base_url or self.DEFAULT_BASE_URL
        self.context_length = context_length

    def run(self, prompt: str, **kwargs: Any) -> RunResult:
        """
        Run a prompt through Ollama.

        Args:
            prompt: The prompt text
            **kwargs: Additional options passed to Ollama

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
        Run a chat conversation through Ollama.

        Args:
            messages: List of chat messages
            system: Optional system prompt
            **kwargs: Additional options

        Returns:
            RunResult with response and metrics
        """
        # Build request
        request_data = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": kwargs.get("temperature", self.temperature),
                "num_predict": kwargs.get("max_tokens", self.max_tokens),
            },
        }

        if system:
            request_data["system"] = system

        if self.context_length:
            request_data["options"]["num_ctx"] = self.context_length

        # Make request
        try:
            with httpx.Client(timeout=self.timeout) as client:
                response, latency_ms = self._measure_latency(
                    lambda: client.post(
                        f"{self.base_url}/api/chat",
                        json=request_data,
                    )
                )

                response.raise_for_status()
                data = response.json()

                # Extract response
                message = data.get("message", {})
                content = message.get("content", "")

                # Extract token counts
                prompt_tokens = data.get("prompt_eval_count", 0)
                completion_tokens = data.get("eval_count", 0)

                return RunResult(
                    response=content,
                    model=self.model,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    total_tokens=prompt_tokens + completion_tokens,
                    latency_ms=latency_ms,
                    finish_reason=data.get("done_reason", "stop"),
                    metadata={
                        "eval_duration": data.get("eval_duration"),
                        "load_duration": data.get("load_duration"),
                        "total_duration": data.get("total_duration"),
                    },
                )

        except httpx.ConnectError:
            return RunResult(
                response="",
                model=self.model,
                error=f"Failed to connect to Ollama at {self.base_url}. Is Ollama running?",
            )
        except httpx.HTTPStatusError as e:
            return RunResult(
                response="",
                model=self.model,
                error=f"Ollama API error: {e.response.status_code} - {e.response.text}",
            )
        except Exception as e:
            return RunResult(
                response="",
                model=self.model,
                error=f"Ollama request failed: {str(e)}",
            )

    def run_generate(
        self,
        prompt: str,
        raw: bool = False,
        **kwargs: Any,
    ) -> RunResult:
        """
        Run using Ollama's generate API (non-chat completion).

        Args:
            prompt: The prompt text
            raw: If True, don't apply chat template
            **kwargs: Additional options

        Returns:
            RunResult with response
        """
        request_data = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "raw": raw,
            "options": {
                "temperature": kwargs.get("temperature", self.temperature),
                "num_predict": kwargs.get("max_tokens", self.max_tokens),
            },
        }

        try:
            with httpx.Client(timeout=self.timeout) as client:
                response, latency_ms = self._measure_latency(
                    lambda: client.post(
                        f"{self.base_url}/api/generate",
                        json=request_data,
                    )
                )

                response.raise_for_status()
                data = response.json()

                return RunResult(
                    response=data.get("response", ""),
                    model=self.model,
                    prompt_tokens=data.get("prompt_eval_count", 0),
                    completion_tokens=data.get("eval_count", 0),
                    total_tokens=data.get("prompt_eval_count", 0) + data.get("eval_count", 0),
                    latency_ms=latency_ms,
                    finish_reason="stop" if data.get("done") else "length",
                )

        except Exception as e:
            return RunResult(
                response="",
                model=self.model,
                error=f"Ollama generate failed: {str(e)}",
            )

    def list_models(self) -> list[str]:
        """List available models on the Ollama server."""
        try:
            with httpx.Client(timeout=10) as client:
                response = client.get(f"{self.base_url}/api/tags")
                response.raise_for_status()
                data = response.json()
                return [m["name"] for m in data.get("models", [])]
        except Exception:
            return []

    def is_available(self) -> bool:
        """Check if Ollama server is available."""
        try:
            with httpx.Client(timeout=5) as client:
                response = client.get(f"{self.base_url}/api/tags")
                return response.status_code == 200
        except Exception:
            return False

    def pull_model(self, model: str) -> bool:
        """Pull a model from Ollama registry."""
        try:
            with httpx.Client(timeout=600) as client:  # Long timeout for downloads
                response = client.post(
                    f"{self.base_url}/api/pull",
                    json={"name": model, "stream": False},
                )
                return response.status_code == 200
        except Exception:
            return False
