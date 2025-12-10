#!/usr/bin/env python3
"""
Example: Evaluating a RAG System

This example demonstrates how to evaluate a Retrieval-Augmented Generation
(RAG) system using the LLM Eval Harness.

RAG evaluation is critical for production systems because it helps identify:
- Poor retrieval (wrong documents)
- Hallucination (answer not grounded in sources)
- Irrelevant responses (doesn't address the question)

Run:
    python examples/eval_rag_system.py
"""

from llm_eval import RAGEvaluator, OllamaRunner, ConsoleReporter
from llm_eval.reporters.base import EvalReport
from llm_eval.evaluators.base import EvalSuite


def main():
    # Initialize the runner (using Ollama for local inference)
    # You could also use OpenAI or Anthropic runners
    runner = OllamaRunner(model="llama3.2")

    # Check if Ollama is available
    if not runner.is_available():
        print("Ollama is not running. Please start Ollama first.")
        print("Install: https://ollama.ai")
        print("Start: ollama serve")
        return

    print("Evaluating RAG System")
    print("=" * 50)

    # Initialize the RAG evaluator
    # The evaluator assesses three key dimensions:
    # 1. Retrieval quality - Are the right documents retrieved?
    # 2. Faithfulness - Is the answer grounded in the sources?
    # 3. Relevance - Does the answer address the question?
    rag_evaluator = RAGEvaluator(
        retrieval_threshold=0.7,
        faithfulness_threshold=0.8,
        relevance_threshold=0.7,
        use_llm_judge=True,  # Use LLM for more nuanced evaluation
    )

    # Example RAG test cases
    # In production, these would come from your actual RAG pipeline
    test_cases = [
        {
            "question": "What is the company's return policy?",
            "retrieved_docs": [
                {
                    "content": "Return Policy: All items can be returned within 30 days of purchase. "
                               "Items must be unused and in original packaging. Refunds are processed "
                               "within 5-7 business days.",
                    "score": 0.95,
                    "source": "policy/returns.md"
                },
                {
                    "content": "For damaged items, please contact customer support immediately. "
                               "We offer free returns for defective products.",
                    "score": 0.82,
                    "source": "policy/damaged-items.md"
                }
            ],
            "response": "Our return policy allows returns within 30 days of purchase. "
                        "Items must be unused and in original packaging. Refunds are typically "
                        "processed within 5-7 business days. For damaged items, contact customer "
                        "support for free returns.",
            "ground_truth": "30 day return policy, items must be unused, 5-7 business days for refund"
        },
        {
            "question": "How do I reset my password?",
            "retrieved_docs": [
                {
                    "content": "Password Reset: Click 'Forgot Password' on the login page. "
                               "Enter your email address. Check your inbox for a reset link. "
                               "The link expires in 24 hours.",
                    "score": 0.91,
                    "source": "help/password-reset.md"
                }
            ],
            "response": "To reset your password: 1) Click 'Forgot Password' on the login page, "
                        "2) Enter your email, 3) Check your inbox for the reset link. "
                        "Note: The link expires in 24 hours.",
            "ground_truth": "Click forgot password, enter email, check inbox, link expires in 24 hours"
        },
        {
            "question": "What are your shipping options?",
            "retrieved_docs": [
                {
                    "content": "Shipping Information: We offer Standard (5-7 days, $5.99), "
                               "Express (2-3 days, $12.99), and Overnight ($24.99) shipping.",
                    "score": 0.88,
                    "source": "help/shipping.md"
                }
            ],
            # This is a HALLUCINATED response - mentions free shipping not in docs
            "response": "We offer three shipping options: Standard (5-7 days, $5.99), "
                        "Express (2-3 days, $12.99), and Overnight ($24.99). "
                        "Free shipping is available on orders over $50!",  # Hallucination!
            "ground_truth": "Standard 5-7 days $5.99, Express 2-3 days $12.99, Overnight $24.99"
        },
    ]

    # Create evaluation report
    report = EvalReport(
        name="RAG System Evaluation",
        description="Evaluating retrieval quality, faithfulness, and relevance",
        model=runner.model,
    )

    # Run evaluations
    for i, test in enumerate(test_cases, 1):
        print(f"\nTest Case {i}: {test['question'][:50]}...")

        # Create evaluation suite
        suite = EvalSuite(
            test_id=f"rag_test_{i}",
            prompt=test["question"],
            response=test["response"],
            model=runner.model,
        )

        # Evaluate
        result = rag_evaluator.evaluate(
            prompt=test["question"],
            response=test["response"],
            retrieved_docs=test["retrieved_docs"],
            ground_truth=test.get("ground_truth"),
            judge_fn=runner.get_run_function(),  # Use LLM as judge
        )

        suite.results.append(result)
        report.add_suite(suite)

        # Print quick summary
        status = "PASS" if result.status.value == "passed" else "FAIL"
        print(f"  Status: {status}")
        print(f"  Score: {result.score:.2%}")

        # Show component scores
        details = result.details
        print(f"  - Retrieval: {details.get('retrieval', {}).get('score', 0):.2%}")
        print(f"  - Faithfulness: {details.get('faithfulness', {}).get('score', 0):.2%}")
        print(f"  - Relevance: {details.get('relevance', {}).get('score', 0):.2%}")

    # Generate final report
    print("\n" + "=" * 50)
    print("FINAL REPORT")
    print("=" * 50)

    reporter = ConsoleReporter(verbose=True)
    reporter.generate(report)

    # Summary insights
    print("\nKey Insights:")
    print("-" * 50)

    report.calculate_summary()
    pass_rate = report.summary.get("pass_rate", 0)
    avg_score = report.summary.get("avg_score", 0)

    print(f"Overall Pass Rate: {pass_rate:.1%}")
    print(f"Average Score: {avg_score:.2f}")

    if avg_score < 0.8:
        print("\nRecommendations:")
        print("- Review retrieval quality - are the right documents being found?")
        print("- Check for hallucinations in responses")
        print("- Ensure answers directly address user questions")


if __name__ == "__main__":
    main()
