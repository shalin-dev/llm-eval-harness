"""
LLM Evaluation Harness - A comprehensive framework for evaluating LLM outputs.

This package provides tools for:
- LLM-as-judge evaluation patterns
- Consistency testing across multiple runs
- RAG (Retrieval-Augmented Generation) evaluation
- Latency and cost tracking
- Multi-model comparison
"""

from llm_eval.evaluators import (
    AccuracyEvaluator,
    ConsistencyEvaluator,
    CostEvaluator,
    LatencyEvaluator,
    LLMJudgeEvaluator,
    RAGEvaluator,
)
from llm_eval.runners import AnthropicRunner, OllamaRunner, OpenAIRunner
from llm_eval.datasets import DatasetLoader
from llm_eval.reporters import ConsoleReporter, HTMLReporter, JSONReporter

__version__ = "0.1.0"

__all__ = [
    # Evaluators
    "AccuracyEvaluator",
    "ConsistencyEvaluator",
    "CostEvaluator",
    "LatencyEvaluator",
    "LLMJudgeEvaluator",
    "RAGEvaluator",
    # Runners
    "AnthropicRunner",
    "OllamaRunner",
    "OpenAIRunner",
    # Dataset
    "DatasetLoader",
    # Reporters
    "ConsoleReporter",
    "HTMLReporter",
    "JSONReporter",
]
