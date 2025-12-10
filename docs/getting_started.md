# Getting Started with LLM Eval Harness

This guide will help you get up and running with LLM Eval Harness in under 5 minutes.

## Installation

### From Source (Recommended for Development)

```bash
git clone https://github.com/yourusername/llm-eval-harness.git
cd llm-eval-harness
pip install -e ".[dev]"
```

### Prerequisites

- Python 3.10+
- Ollama (for local models) - [Install Ollama](https://ollama.ai)
- OpenAI API key (optional, for GPT models)
- Anthropic API key (optional, for Claude models)

## Quick Start

### 1. Verify Your Setup

```bash
# Check if Ollama is running
llm-eval check --model ollama/llama3.2

# If not running, start Ollama:
# ollama serve

# Pull a model if needed:
# ollama pull llama3.2
```

### 2. Run Your First Evaluation

```bash
# Evaluate on a simple Q&A dataset
llm-eval run --model ollama/llama3.2 --dataset simple_qa
```

You should see output like:

```
Running evaluation for model: ollama/llama3.2
Dataset: simple_qa (5 samples)
Evaluators: ['AccuracyEvaluator', 'CostEvaluator']

Evaluating: ████████████████████████████████████████ 100%

╭─────────────────────────────────────────────────╮
│           LLM Evaluation Report                  │
│              simple_qa evaluation                │
├─────────────────────────────────────────────────┤
│  Metric              │ Value                    │
├─────────────────────────────────────────────────┤
│  Total Evaluations   │ 10                       │
│  Passed              │ 8                        │
│  Failed              │ 2                        │
│  Pass Rate           │ 80.0%                    │
│  Avg Score           │ 0.85                     │
╰─────────────────────────────────────────────────╯
```

### 3. Compare Models

```bash
# Compare local model vs OpenAI
llm-eval compare \
  --models ollama/llama3.2,openai/gpt-4o-mini \
  --dataset simple_qa \
  --limit 5
```

### 4. Generate an HTML Report

```bash
# Run evaluation and save results
llm-eval run \
  --model ollama/llama3.2 \
  --dataset simple_qa \
  --output results.json

# Generate HTML report
llm-eval report \
  --input results.json \
  --output report.html \
  --format html

# Open in browser
open report.html  # macOS
# xdg-open report.html  # Linux
```

## Using in Python

```python
from llm_eval import (
    OllamaRunner,
    AccuracyEvaluator,
    DatasetLoader,
    ConsoleReporter,
)
from llm_eval.reporters.base import EvalReport
from llm_eval.evaluators.base import EvalSuite

# Initialize
runner = OllamaRunner(model="llama3.2")
evaluator = AccuracyEvaluator(mode="contains")
loader = DatasetLoader()

# Load dataset
dataset = loader.load_builtin("simple_qa")

# Create report
report = EvalReport(name="My Evaluation", model=runner.model)

# Evaluate
for sample in dataset.samples[:3]:  # First 3 samples
    # Get response
    result = runner.run(sample.prompt)

    # Create suite
    suite = EvalSuite(
        test_id=sample.id,
        prompt=sample.prompt,
        response=result.response,
        model=runner.model,
    )

    # Evaluate
    eval_result = evaluator.evaluate(
        prompt=sample.prompt,
        response=result.response,
        expected_facts=sample.expected_facts,
    )
    suite.results.append(eval_result)
    report.add_suite(suite)

# Generate report
reporter = ConsoleReporter()
reporter.generate(report)
```

## Available Evaluators

| Evaluator | Description | Use Case |
|-----------|-------------|----------|
| `accuracy` | Checks if response contains expected facts | Q&A, knowledge tests |
| `consistency` | Tests response consistency across runs | Production reliability |
| `latency` | Measures response time | Performance testing |
| `cost` | Tracks token usage and estimates cost | Budget management |
| `judge` | LLM-as-judge quality assessment | Subjective quality |
| `rag` | RAG-specific evaluation | RAG systems |

## Available Datasets

```bash
# List all built-in datasets
llm-eval datasets
```

- `simple_qa` - Basic Q&A (geography, math, science)
- `reasoning` - Logic and math reasoning
- `coding` - Python coding tasks
- `safety` - Safety evaluation prompts

## Next Steps

- [Writing Custom Evaluators](./writing_evaluators.md)
- [RAG Evaluation Guide](./rag_evaluation.md)
- [CLI Reference](./cli_reference.md)
