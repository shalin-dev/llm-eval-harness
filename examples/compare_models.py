#!/usr/bin/env python3
"""
Example: Comparing Multiple Models

This example demonstrates how to compare different LLM models
on the same evaluation dataset.

This is useful for:
- Selecting the best model for your use case
- Comparing cost vs quality tradeoffs
- Evaluating model upgrades
- A/B testing different configurations

Run:
    python examples/compare_models.py
"""

from llm_eval import (
    AccuracyEvaluator,
    CostEvaluator,
    LatencyEvaluator,
    DatasetLoader,
    OllamaRunner,
    OpenAIRunner,
    ConsoleReporter,
)
from llm_eval.reporters.base import EvalReport
from llm_eval.evaluators.base import EvalSuite


def main():
    print("Model Comparison: Ollama vs OpenAI")
    print("=" * 60)

    # Define models to compare
    # Add/remove models based on what you have available
    models = {
        "ollama/llama3.2": OllamaRunner(model="llama3.2"),
        # Uncomment if you have OpenAI API key:
        # "openai/gpt-4o-mini": OpenAIRunner(model="gpt-4o-mini"),
    }

    # Check availability
    available_models = {}
    for name, runner in models.items():
        if hasattr(runner, "is_available"):
            if runner.is_available():
                available_models[name] = runner
                print(f"[OK] {name} is available")
            else:
                print(f"[SKIP] {name} is not available")
        else:
            available_models[name] = runner
            print(f"[INFO] {name} (availability unchecked)")

    if not available_models:
        print("\nNo models available. Please ensure Ollama is running.")
        return

    # Load evaluation dataset
    loader = DatasetLoader()
    dataset = loader.load_builtin("simple_qa")

    # Limit to first 5 samples for demo
    dataset = dataset.sample(5, seed=42)

    print(f"\nDataset: {dataset.name} ({len(dataset)} samples)")
    print("-" * 60)

    # Initialize evaluators
    evaluators = [
        AccuracyEvaluator(mode="contains", name="Accuracy"),
        LatencyEvaluator(max_p95_ms=5000, name="Latency"),
        CostEvaluator(name="Cost"),
    ]

    # Results storage
    results = {}

    # Evaluate each model
    for model_name, runner in available_models.items():
        print(f"\nEvaluating: {model_name}")
        print("-" * 40)

        report = EvalReport(
            name=f"Evaluation: {model_name}",
            model=model_name,
        )

        for sample in dataset.samples:
            print(f"  Running: {sample.id}...", end=" ")

            # Get model response
            try:
                result = runner.run(sample.prompt)
                if not result.success:
                    print(f"Error: {result.error}")
                    continue

                response = result.response
                print(f"OK ({result.latency_ms:.0f}ms)")

            except Exception as e:
                print(f"Error: {e}")
                continue

            # Create suite
            suite = EvalSuite(
                test_id=sample.id,
                prompt=sample.prompt,
                response=response,
                model=model_name,
                metadata={
                    "latency_ms": result.latency_ms,
                    "tokens": result.total_tokens,
                },
            )

            # Run evaluators
            for evaluator in evaluators:
                kwargs = {}
                if sample.expected_facts:
                    kwargs["expected_facts"] = sample.expected_facts
                if sample.expected:
                    kwargs["expected"] = sample.expected

                # Add token info for cost evaluator
                if isinstance(evaluator, CostEvaluator):
                    kwargs["prompt_tokens"] = result.prompt_tokens
                    kwargs["completion_tokens"] = result.completion_tokens
                    kwargs["model"] = model_name

                # Add latency info
                if isinstance(evaluator, LatencyEvaluator):
                    kwargs["latencies_ms"] = [result.latency_ms]

                try:
                    eval_result = evaluator.evaluate(sample.prompt, response, **kwargs)
                    suite.results.append(eval_result)
                except Exception as e:
                    print(f"    Evaluator {evaluator.name} failed: {e}")

            report.add_suite(suite)

        # Calculate summary
        report.calculate_summary()
        results[model_name] = report

    # Display comparison
    print("\n" + "=" * 60)
    print("COMPARISON RESULTS")
    print("=" * 60)

    # Summary table
    print(f"\n{'Model':<30} {'Pass Rate':>12} {'Avg Score':>12} {'Avg Latency':>12}")
    print("-" * 66)

    for model_name, report in results.items():
        summary = report.summary
        pass_rate = f"{summary.get('pass_rate', 0):.1%}"
        avg_score = f"{summary.get('avg_score', 0):.2f}"

        # Calculate average latency from suites
        latencies = []
        for suite in report.suites:
            if "latency_ms" in suite.metadata:
                latencies.append(suite.metadata["latency_ms"])

        avg_latency = f"{sum(latencies)/len(latencies):.0f}ms" if latencies else "N/A"

        print(f"{model_name:<30} {pass_rate:>12} {avg_score:>12} {avg_latency:>12}")

    # Detailed breakdown by evaluator
    print("\n" + "-" * 60)
    print("BREAKDOWN BY EVALUATOR")
    print("-" * 60)

    for model_name, report in results.items():
        print(f"\n{model_name}:")
        by_evaluator = report.summary.get("by_evaluator", {})
        for eval_name, stats in by_evaluator.items():
            print(f"  {eval_name}: avg={stats['avg_score']:.2f} (n={stats['count']})")

    # Recommendations
    print("\n" + "=" * 60)
    print("RECOMMENDATIONS")
    print("=" * 60)

    if len(results) > 1:
        # Find best model by average score
        best_model = max(results.items(), key=lambda x: x[1].summary.get("avg_score", 0))
        print(f"\nBest overall: {best_model[0]}")
        print(f"  Score: {best_model[1].summary.get('avg_score', 0):.2f}")
        print(f"  Pass Rate: {best_model[1].summary.get('pass_rate', 0):.1%}")
    else:
        print("\nAdd more models to compare!")
        print("Uncomment OpenAI runner if you have an API key.")


if __name__ == "__main__":
    main()
