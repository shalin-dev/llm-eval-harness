"""
Command-line interface for LLM Eval Harness.

Provides a user-friendly CLI for running evaluations, comparing models,
and generating reports.

Usage:
    llm-eval run --config eval_config.yaml --model ollama/llama3.2
    llm-eval compare --models ollama/llama3.2,openai/gpt-4 --dataset simple_qa
    llm-eval report --input results.json --output report.html
"""

import json
import sys
from pathlib import Path
from typing import Optional

import click
import yaml

from llm_eval.datasets import DatasetLoader
from llm_eval.evaluators import (
    AccuracyEvaluator,
    ConsistencyEvaluator,
    CostEvaluator,
    LatencyEvaluator,
    LLMJudgeEvaluator,
    RAGEvaluator,
)
from llm_eval.evaluators.base import EvalSuite
from llm_eval.reporters import ConsoleReporter, HTMLReporter, JSONReporter
from llm_eval.reporters.base import EvalReport
from llm_eval.runners import AnthropicRunner, OllamaRunner, OpenAIRunner


def get_runner(model_spec: str):
    """
    Get a runner for the specified model.

    Model spec format: provider/model_name
    Examples:
        - ollama/llama3.2
        - openai/gpt-4o-mini
        - anthropic/claude-3-5-sonnet-20241022

    Args:
        model_spec: Model specification string

    Returns:
        Configured runner instance
    """
    if "/" in model_spec:
        provider, model = model_spec.split("/", 1)
    else:
        # Default to ollama for unqualified names
        provider = "ollama"
        model = model_spec

    provider = provider.lower()

    if provider == "ollama":
        return OllamaRunner(model=model)
    elif provider == "openai":
        return OpenAIRunner(model=model)
    elif provider == "anthropic":
        return AnthropicRunner(model=model)
    else:
        raise ValueError(f"Unknown provider: {provider}")


def get_evaluators(evaluator_names: list[str], runner=None) -> list:
    """Get evaluator instances by name."""
    evaluators = []

    for name in evaluator_names:
        name_lower = name.lower()

        if name_lower == "accuracy":
            evaluators.append(AccuracyEvaluator(mode="contains"))
        elif name_lower == "consistency":
            evaluators.append(ConsistencyEvaluator(n_runs=3))
        elif name_lower == "latency":
            evaluators.append(LatencyEvaluator(max_p95_ms=5000))
        elif name_lower == "cost":
            evaluators.append(CostEvaluator())
        elif name_lower == "llm_judge" or name_lower == "judge":
            judge_fn = runner.get_run_function() if runner else None
            evaluators.append(LLMJudgeEvaluator(judge_fn=judge_fn))
        elif name_lower == "rag":
            judge_fn = runner.get_run_function() if runner else None
            evaluators.append(RAGEvaluator(judge_fn=judge_fn))
        else:
            click.echo(f"Warning: Unknown evaluator '{name}', skipping", err=True)

    return evaluators


@click.group()
@click.version_option(version="0.1.0")
def main():
    """
    LLM Eval Harness - Evaluate LLM outputs with confidence.

    A comprehensive framework for evaluating LLM outputs with
    LLM-as-judge, consistency, RAG evaluation, and more.

    Examples:

        # Run evaluation with Ollama
        llm-eval run --model ollama/llama3.2 --dataset simple_qa

        # Compare two models
        llm-eval compare --models ollama/llama3.2,openai/gpt-4o-mini

        # Generate HTML report from results
        llm-eval report --input results.json --format html
    """
    pass


@main.command()
@click.option(
    "--model", "-m",
    required=True,
    help="Model to evaluate (e.g., ollama/llama3.2, openai/gpt-4o-mini)"
)
@click.option(
    "--dataset", "-d",
    default="simple_qa",
    help="Dataset to use (builtin name or path to JSON/YAML)"
)
@click.option(
    "--evaluators", "-e",
    default="accuracy,cost",
    help="Comma-separated list of evaluators (accuracy,consistency,latency,cost,judge,rag)"
)
@click.option(
    "--output", "-o",
    help="Output file path (JSON)"
)
@click.option(
    "--config", "-c",
    type=click.Path(exists=True),
    help="Path to YAML config file"
)
@click.option(
    "--limit", "-n",
    type=int,
    help="Limit number of samples to evaluate"
)
@click.option(
    "--verbose", "-v",
    is_flag=True,
    help="Show verbose output"
)
def run(model: str, dataset: str, evaluators: str, output: Optional[str],
        config: Optional[str], limit: Optional[int], verbose: bool):
    """
    Run evaluation against a model.

    Examples:

        # Basic evaluation
        llm-eval run --model ollama/llama3.2 --dataset simple_qa

        # With specific evaluators
        llm-eval run -m openai/gpt-4o-mini -d reasoning -e accuracy,judge

        # Save results to file
        llm-eval run -m ollama/mistral -d simple_qa -o results.json
    """
    click.echo(f"Running evaluation for model: {model}")

    # Load config if provided
    eval_config = {}
    if config:
        with open(config) as f:
            eval_config = yaml.safe_load(f)

    # Get runner
    try:
        runner = get_runner(model)
    except Exception as e:
        click.echo(f"Error creating runner: {e}", err=True)
        sys.exit(1)

    # Check if runner is available
    if hasattr(runner, "is_available") and not runner.is_available():
        click.echo(f"Warning: {model} may not be available. Continuing anyway...", err=True)

    # Load dataset
    loader = DatasetLoader()
    try:
        if Path(dataset).exists():
            if dataset.endswith(".yaml") or dataset.endswith(".yml"):
                eval_dataset = loader.load_yaml(dataset)
            else:
                eval_dataset = loader.load_json(dataset)
        else:
            eval_dataset = loader.load_builtin(dataset)
    except Exception as e:
        click.echo(f"Error loading dataset: {e}", err=True)
        click.echo(f"Available built-in datasets: {', '.join(loader.list_builtin())}")
        sys.exit(1)

    if limit:
        eval_dataset = eval_dataset.sample(limit)

    click.echo(f"Dataset: {eval_dataset.name} ({len(eval_dataset)} samples)")

    # Get evaluators
    evaluator_list = [e.strip() for e in evaluators.split(",")]
    eval_instances = get_evaluators(evaluator_list, runner)

    if not eval_instances:
        click.echo("No valid evaluators specified", err=True)
        sys.exit(1)

    click.echo(f"Evaluators: {[e.name for e in eval_instances]}")
    click.echo()

    # Create report
    report = EvalReport(
        name=f"Evaluation: {model} on {eval_dataset.name}",
        description=eval_dataset.description,
        model=model,
    )

    # Run evaluations
    with click.progressbar(eval_dataset.samples, label="Evaluating") as samples:
        for sample in samples:
            # Get model response
            try:
                result = runner.run(sample.prompt)
                if not result.success:
                    if verbose:
                        click.echo(f"\nError for {sample.id}: {result.error}")
                    continue
                response = result.response
            except Exception as e:
                if verbose:
                    click.echo(f"\nError running {sample.id}: {e}")
                continue

            # Create suite for this sample
            suite = EvalSuite(
                test_id=sample.id,
                prompt=sample.prompt,
                response=response,
                model=model,
            )

            # Run each evaluator
            for evaluator in eval_instances:
                try:
                    kwargs = {}
                    if sample.expected:
                        kwargs["expected"] = sample.expected
                    if sample.expected_facts:
                        kwargs["expected_facts"] = sample.expected_facts

                    # Special handling for some evaluators
                    if isinstance(evaluator, ConsistencyEvaluator):
                        kwargs["run_fn"] = runner.get_run_function()
                    if isinstance(evaluator, LatencyEvaluator):
                        kwargs["run_fn"] = runner.get_run_function()
                        kwargs["n_samples"] = 3

                    eval_result = evaluator.evaluate(sample.prompt, response, **kwargs)
                    suite.results.append(eval_result)
                except Exception as e:
                    if verbose:
                        click.echo(f"\nEvaluator {evaluator.name} failed: {e}")

            report.add_suite(suite)

    # Generate report
    report.calculate_summary()

    # Console output
    console_reporter = ConsoleReporter(verbose=verbose)
    console_reporter.generate(report)

    # Save to file if requested
    if output:
        json_reporter = JSONReporter()
        json_reporter.generate(report, output)
        click.echo(f"\nResults saved to: {output}")


@main.command()
@click.option(
    "--models", "-m",
    required=True,
    help="Comma-separated list of models to compare"
)
@click.option(
    "--dataset", "-d",
    default="simple_qa",
    help="Dataset to use for comparison"
)
@click.option(
    "--evaluators", "-e",
    default="accuracy,latency,cost",
    help="Comma-separated list of evaluators"
)
@click.option(
    "--output", "-o",
    help="Output file path (JSON)"
)
@click.option(
    "--limit", "-n",
    type=int,
    default=10,
    help="Limit number of samples"
)
def compare(models: str, dataset: str, evaluators: str, output: Optional[str], limit: int):
    """
    Compare multiple models on the same dataset.

    Examples:

        # Compare Ollama and OpenAI
        llm-eval compare --models ollama/llama3.2,openai/gpt-4o-mini

        # Compare with specific dataset
        llm-eval compare -m ollama/mistral,ollama/llama3.2 -d reasoning
    """
    model_list = [m.strip() for m in models.split(",")]
    click.echo(f"Comparing models: {model_list}")

    # Load dataset
    loader = DatasetLoader()
    try:
        if Path(dataset).exists():
            eval_dataset = loader.load_json(dataset)
        else:
            eval_dataset = loader.load_builtin(dataset)
    except Exception as e:
        click.echo(f"Error loading dataset: {e}", err=True)
        sys.exit(1)

    if limit:
        eval_dataset = eval_dataset.sample(limit)

    # Results by model
    results = {}

    for model_spec in model_list:
        click.echo(f"\nEvaluating: {model_spec}")

        try:
            runner = get_runner(model_spec)
        except Exception as e:
            click.echo(f"Error: {e}", err=True)
            continue

        evaluator_list = [e.strip() for e in evaluators.split(",")]
        eval_instances = get_evaluators(evaluator_list, runner)

        report = EvalReport(name=model_spec, model=model_spec)

        for sample in eval_dataset.samples:
            try:
                result = runner.run(sample.prompt)
                if not result.success:
                    continue

                suite = EvalSuite(
                    test_id=sample.id,
                    prompt=sample.prompt,
                    response=result.response,
                    model=model_spec,
                )

                for evaluator in eval_instances:
                    kwargs = {}
                    if sample.expected:
                        kwargs["expected"] = sample.expected
                    if sample.expected_facts:
                        kwargs["expected_facts"] = sample.expected_facts

                    try:
                        eval_result = evaluator.evaluate(sample.prompt, result.response, **kwargs)
                        suite.results.append(eval_result)
                    except Exception:
                        pass

                report.add_suite(suite)
            except Exception:
                pass

        report.calculate_summary()
        results[model_spec] = report.summary

    # Display comparison
    click.echo("\n" + "=" * 60)
    click.echo("COMPARISON RESULTS")
    click.echo("=" * 60)

    # Table header
    click.echo(f"\n{'Model':<30} {'Pass Rate':>12} {'Avg Score':>12}")
    click.echo("-" * 54)

    for model_spec, summary in results.items():
        pass_rate = f"{summary.get('pass_rate', 0):.1%}"
        avg_score = f"{summary.get('avg_score', 0):.2f}"
        click.echo(f"{model_spec:<30} {pass_rate:>12} {avg_score:>12}")

    # Save comparison results
    if output:
        with open(output, "w") as f:
            json.dump({"comparison": results}, f, indent=2)
        click.echo(f"\nResults saved to: {output}")


@main.command()
@click.option(
    "--input", "-i",
    required=True,
    type=click.Path(exists=True),
    help="Input JSON results file"
)
@click.option(
    "--output", "-o",
    required=True,
    help="Output file path"
)
@click.option(
    "--format", "-f",
    type=click.Choice(["html", "json", "console"]),
    default="html",
    help="Output format"
)
def report(input: str, output: str, format: str):
    """
    Generate a report from evaluation results.

    Examples:

        # Generate HTML report
        llm-eval report --input results.json --output report.html

        # Generate JSON report
        llm-eval report -i results.json -o report.json -f json
    """
    # Load results
    with open(input) as f:
        data = json.load(f)

    # Create report from data
    eval_report = EvalReport(
        name=data.get("report_name", "Evaluation Report"),
        description=data.get("description", ""),
        model=data.get("model", ""),
    )

    # Populate from loaded data
    if "summary" in data:
        eval_report.summary = data["summary"]

    # Generate output
    if format == "html":
        reporter = HTMLReporter()
        reporter.generate(eval_report, output)
        click.echo(f"HTML report generated: {output}")
    elif format == "json":
        reporter = JSONReporter()
        reporter.generate(eval_report, output)
        click.echo(f"JSON report generated: {output}")
    else:
        reporter = ConsoleReporter()
        reporter.generate(eval_report, output)


@main.command()
def datasets():
    """List available built-in datasets."""
    loader = DatasetLoader()
    click.echo("Available built-in datasets:")
    click.echo()

    for name in loader.list_builtin():
        dataset = loader.load_builtin(name)
        click.echo(f"  {name}")
        click.echo(f"    Samples: {len(dataset)}")
        click.echo(f"    Description: {dataset.description}")
        click.echo()


@main.command()
def evaluators():
    """List available evaluators."""
    click.echo("Available evaluators:")
    click.echo()

    evals = [
        ("accuracy", "Check factual accuracy against expected answers/facts"),
        ("consistency", "Test if model gives consistent responses"),
        ("latency", "Measure response time and check against thresholds"),
        ("cost", "Track token usage and estimate costs"),
        ("judge", "Use LLM-as-judge pattern for quality assessment"),
        ("rag", "Evaluate RAG systems (retrieval, faithfulness, relevance)"),
    ]

    for name, desc in evals:
        click.echo(f"  {name}")
        click.echo(f"    {desc}")
        click.echo()


@main.command()
@click.option("--model", "-m", default="ollama/llama3.2", help="Model to test")
def check(model: str):
    """Check if a model/provider is available."""
    click.echo(f"Checking model: {model}")

    try:
        runner = get_runner(model)

        if hasattr(runner, "is_available"):
            if runner.is_available():
                click.echo(f"[OK] {model} is available")

                # Test with simple prompt
                result = runner.run("Say 'hello' and nothing else.")
                if result.success:
                    click.echo(f"[OK] Test prompt successful")
                    click.echo(f"    Response: {result.response[:100]}")
                    click.echo(f"    Latency: {result.latency_ms:.0f}ms")
                else:
                    click.echo(f"[WARN] Test failed: {result.error}")
            else:
                click.echo(f"[ERROR] {model} is not available")
        else:
            click.echo(f"[INFO] Cannot check availability for {model}")

    except Exception as e:
        click.echo(f"[ERROR] {e}")


if __name__ == "__main__":
    main()
