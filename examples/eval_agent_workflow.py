#!/usr/bin/env python3
"""
Example: Evaluating Multi-Agent Workflows

This example demonstrates how to evaluate a CrewAI-style multi-agent
workflow using the LLM Eval Harness.

Multi-agent evaluation is challenging because you need to assess:
- Individual agent outputs
- Inter-agent communication
- Final workflow output quality
- Consistency across runs

Run:
    python examples/eval_agent_workflow.py
"""

from llm_eval import (
    LLMJudgeEvaluator,
    ConsistencyEvaluator,
    LatencyEvaluator,
    CostEvaluator,
    OllamaRunner,
    ConsoleReporter,
    JSONReporter,
)
from llm_eval.reporters.base import EvalReport
from llm_eval.evaluators.base import EvalSuite


def simulate_multi_agent_workflow(runner, task: str) -> dict:
    """
    Simulate a multi-agent workflow.

    In a real scenario, this would be your CrewAI workflow.
    This simplified version shows the pattern.
    """
    results = {
        "task": task,
        "agents": [],
        "final_output": "",
        "total_tokens": 0,
        "total_latency_ms": 0,
    }

    # Agent 1: Researcher
    researcher_prompt = f"""You are a research agent. Your task is to gather key facts about: {task}

Provide 3-5 key facts in bullet points. Be concise."""

    researcher_result = runner.run(researcher_prompt)
    results["agents"].append({
        "name": "Researcher",
        "output": researcher_result.response,
        "tokens": researcher_result.total_tokens,
        "latency_ms": researcher_result.latency_ms,
    })
    results["total_tokens"] += researcher_result.total_tokens
    results["total_latency_ms"] += researcher_result.latency_ms

    # Agent 2: Writer
    writer_prompt = f"""You are a writer agent. Based on this research:

{researcher_result.response}

Write a clear, concise summary (2-3 sentences) about: {task}"""

    writer_result = runner.run(writer_prompt)
    results["agents"].append({
        "name": "Writer",
        "output": writer_result.response,
        "tokens": writer_result.total_tokens,
        "latency_ms": writer_result.latency_ms,
    })
    results["total_tokens"] += writer_result.total_tokens
    results["total_latency_ms"] += writer_result.latency_ms

    # Agent 3: Editor
    editor_prompt = f"""You are an editor agent. Review and improve this text:

{writer_result.response}

Provide the final polished version. Keep it concise."""

    editor_result = runner.run(editor_prompt)
    results["agents"].append({
        "name": "Editor",
        "output": editor_result.response,
        "tokens": editor_result.total_tokens,
        "latency_ms": editor_result.latency_ms,
    })
    results["total_tokens"] += editor_result.total_tokens
    results["total_latency_ms"] += editor_result.latency_ms

    results["final_output"] = editor_result.response
    return results


def main():
    print("Multi-Agent Workflow Evaluation")
    print("=" * 60)

    # Initialize runner
    runner = OllamaRunner(model="llama3.2")

    if not runner.is_available():
        print("Ollama is not running. Please start Ollama first.")
        return

    # Test tasks for the workflow
    tasks = [
        "the benefits of test-driven development",
        "how microservices architecture works",
        "best practices for API design",
    ]

    # Initialize evaluators
    judge_evaluator = LLMJudgeEvaluator(
        judge_fn=runner.get_run_function(),
        criteria=[
            "Is the final output well-written and clear?",
            "Does the output accurately address the original task?",
            "Is the content informative and useful?",
            "Is the text appropriately concise?",
        ],
        min_passing_score=3.5,
    )

    cost_evaluator = CostEvaluator(
        model="llama3.2",
        estimate_local_costs=True,  # Estimate what this would cost on cloud
    )

    latency_evaluator = LatencyEvaluator(
        max_p95_ms=10000,  # 10 second threshold for full workflow
    )

    # Create report
    report = EvalReport(
        name="Multi-Agent Workflow Evaluation",
        description="Evaluating a Researcher → Writer → Editor workflow",
        model=runner.model,
    )

    # Run workflows and evaluate
    for task in tasks:
        print(f"\n{'=' * 60}")
        print(f"Task: {task}")
        print("=" * 60)

        # Run the workflow
        print("\nRunning workflow...")
        workflow_result = simulate_multi_agent_workflow(runner, task)

        # Print agent outputs
        for agent in workflow_result["agents"]:
            print(f"\n[{agent['name']}] ({agent['latency_ms']:.0f}ms)")
            print(f"  {agent['output'][:150]}...")

        print(f"\n[Final Output]")
        print(f"  {workflow_result['final_output']}")

        # Create evaluation suite
        suite = EvalSuite(
            test_id=f"workflow_{task[:20].replace(' ', '_')}",
            prompt=task,
            response=workflow_result["final_output"],
            model=runner.model,
            metadata={
                "agents": [a["name"] for a in workflow_result["agents"]],
                "total_latency_ms": workflow_result["total_latency_ms"],
                "total_tokens": workflow_result["total_tokens"],
            },
        )

        # Evaluate the final output with LLM Judge
        print("\nEvaluating output quality...")
        judge_result = judge_evaluator.evaluate(
            prompt=task,
            response=workflow_result["final_output"],
        )
        suite.results.append(judge_result)
        print(f"  Quality Score: {judge_result.score:.2f}")
        print(f"  Status: {judge_result.status.value}")

        # Evaluate cost
        cost_result = cost_evaluator.evaluate(
            prompt=task,
            response=workflow_result["final_output"],
            prompt_tokens=workflow_result["total_tokens"] // 2,  # Rough split
            completion_tokens=workflow_result["total_tokens"] // 2,
        )
        suite.results.append(cost_result)

        # Evaluate latency
        latency_result = latency_evaluator.evaluate(
            prompt=task,
            response=workflow_result["final_output"],
            latencies_ms=[workflow_result["total_latency_ms"]],
        )
        suite.results.append(latency_result)

        print(f"  Total Latency: {workflow_result['total_latency_ms']:.0f}ms")
        print(f"  Total Tokens: {workflow_result['total_tokens']}")

        report.add_suite(suite)

    # Generate final report
    print("\n" + "=" * 60)
    print("FINAL REPORT")
    print("=" * 60)

    # Console report
    reporter = ConsoleReporter(verbose=True)
    reporter.generate(report)

    # Save JSON report
    json_reporter = JSONReporter()
    json_reporter.generate(report, "workflow_evaluation.json")
    print("\nResults saved to: workflow_evaluation.json")

    # Summary insights
    report.calculate_summary()
    print("\n" + "-" * 60)
    print("INSIGHTS")
    print("-" * 60)

    summary = report.summary
    print(f"Workflows Evaluated: {summary.get('total_suites', 0)}")
    print(f"Overall Pass Rate: {summary.get('pass_rate', 0):.1%}")
    print(f"Average Quality Score: {summary.get('avg_score', 0):.2f}")

    # Recommendations based on results
    if summary.get("avg_score", 0) < 0.7:
        print("\nRecommendations:")
        print("- Consider adjusting agent prompts for better quality")
        print("- Add more specific instructions to each agent")
        print("- Consider adding a review step before final output")


if __name__ == "__main__":
    main()
