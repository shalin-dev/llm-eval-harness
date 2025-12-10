"""
Console reporter for terminal output.

Uses rich for beautiful terminal formatting.
"""

from typing import Optional

from llm_eval.evaluators.base import EvalResult, EvalStatus
from llm_eval.reporters.base import BaseReporter, EvalReport


class ConsoleReporter(BaseReporter):
    """
    Reporter that outputs evaluation results to the console.

    Uses rich library for colorful, formatted output.

    Example:
        >>> reporter = ConsoleReporter()
        >>> reporter.generate(report)
        # Prints formatted results to terminal
    """

    def __init__(
        self,
        show_details: bool = True,
        show_metadata: bool = False,
        color: bool = True,
        verbose: bool = False,
    ):
        """
        Initialize console reporter.

        Args:
            show_details: Whether to show evaluation details
            show_metadata: Whether to show metadata
            color: Whether to use colored output
            verbose: Whether to show verbose output
        """
        self.show_details = show_details
        self.show_metadata = show_metadata
        self.color = color
        self.verbose = verbose

    def generate(self, report: EvalReport, output_path: Optional[str] = None) -> str:
        """Generate and print the console report."""
        try:
            from rich.console import Console
            from rich.table import Table
            from rich.panel import Panel
            from rich.text import Text

            console = Console(force_terminal=self.color)

            # Calculate summary if not done
            if not report.summary:
                report.calculate_summary()

            # Header
            console.print()
            console.print(Panel.fit(
                f"[bold blue]{report.name}[/bold blue]\n"
                f"[dim]{report.description}[/dim]" if report.description else f"[bold blue]{report.name}[/bold blue]",
                title="LLM Evaluation Report",
                subtitle=f"Model: {report.model}" if report.model else None,
            ))
            console.print()

            # Summary table
            self._print_summary(console, report.summary)

            # Results by evaluator
            if report.results:
                self._print_results_table(console, report.results)

            # Suites
            for suite in report.suites:
                self._print_suite(console, suite)

            console.print()

            # If output path provided, also save to file
            if output_path:
                with open(output_path, "w") as f:
                    # Create a string console for file output
                    string_console = Console(file=f, force_terminal=False)
                    string_console.print(f"LLM Evaluation Report: {report.name}")
                    string_console.print(f"Generated: {report.timestamp}")
                    string_console.print(f"Summary: {report.summary}")
                return output_path

            return "Report printed to console"

        except ImportError:
            # Fallback to plain text
            return self._generate_plain(report, output_path)

    def _print_summary(self, console: "Console", summary: dict) -> None:
        """Print summary statistics."""
        from rich.table import Table

        table = Table(title="Summary", show_header=True, header_style="bold magenta")
        table.add_column("Metric", style="cyan")
        table.add_column("Value", justify="right")

        table.add_row("Total Evaluations", str(summary.get("total_evaluations", 0)))
        table.add_row("Passed", f"[green]{summary.get('passed', 0)}[/green]")
        table.add_row("Failed", f"[red]{summary.get('failed', 0)}[/red]")
        table.add_row("Warnings", f"[yellow]{summary.get('warnings', 0)}[/yellow]")
        table.add_row("Pass Rate", f"{summary.get('pass_rate', 0):.1%}")
        table.add_row("Avg Score", f"{summary.get('avg_score', 0):.2f}")

        console.print(table)
        console.print()

    def _print_results_table(self, console: "Console", results: list[EvalResult]) -> None:
        """Print a table of results."""
        from rich.table import Table

        table = Table(title="Evaluation Results", show_header=True)
        table.add_column("Evaluator", style="cyan")
        table.add_column("Status", justify="center")
        table.add_column("Score", justify="right")
        table.add_column("Message")

        for result in results:
            status_color = self._get_status_color(result.status)
            table.add_row(
                result.evaluator_name,
                f"[{status_color}]{result.status.value.upper()}[/{status_color}]",
                f"{result.score:.2f}",
                result.message[:60] + "..." if len(result.message) > 60 else result.message,
            )

        console.print(table)
        console.print()

    def _print_suite(self, console: "Console", suite: "EvalSuite") -> None:
        """Print an evaluation suite."""
        from rich.panel import Panel
        from rich.table import Table

        # Suite header
        status = "[green]PASSED[/green]" if suite.passed else "[red]FAILED[/red]"
        console.print(Panel(
            f"[bold]Test ID:[/bold] {suite.test_id}\n"
            f"[bold]Status:[/bold] {status}\n"
            f"[bold]Score:[/bold] {suite.overall_score:.2f}",
            title=f"Suite: {suite.test_id}",
        ))

        if self.verbose:
            console.print(f"[dim]Prompt: {suite.prompt[:100]}...[/dim]")
            console.print(f"[dim]Response: {suite.response[:100]}...[/dim]")

        # Results table
        if suite.results:
            table = Table(show_header=True, header_style="dim")
            table.add_column("Evaluator")
            table.add_column("Status")
            table.add_column("Score")
            table.add_column("Message")

            for result in suite.results:
                status_color = self._get_status_color(result.status)
                table.add_row(
                    result.evaluator_name,
                    f"[{status_color}]{result.status.value}[/{status_color}]",
                    f"{result.score:.2f}",
                    result.message[:50],
                )

            console.print(table)

        console.print()

    def _get_status_color(self, status: EvalStatus) -> str:
        """Get color for status."""
        colors = {
            EvalStatus.PASSED: "green",
            EvalStatus.FAILED: "red",
            EvalStatus.WARNING: "yellow",
            EvalStatus.ERROR: "red bold",
            EvalStatus.SKIPPED: "dim",
        }
        return colors.get(status, "white")

    def format_result(self, result: EvalResult) -> str:
        """Format a single result for display."""
        status_symbols = {
            EvalStatus.PASSED: "✓",
            EvalStatus.FAILED: "✗",
            EvalStatus.WARNING: "⚠",
            EvalStatus.ERROR: "⚡",
            EvalStatus.SKIPPED: "○",
        }
        symbol = status_symbols.get(result.status, "?")
        return f"{symbol} [{result.evaluator_name}] {result.score:.2f} - {result.message}"

    def _generate_plain(self, report: EvalReport, output_path: Optional[str]) -> str:
        """Generate plain text output without rich."""
        lines = [
            "=" * 60,
            f"LLM Evaluation Report: {report.name}",
            f"Model: {report.model}",
            f"Generated: {report.timestamp}",
            "=" * 60,
            "",
            "Summary:",
            f"  Total Evaluations: {report.summary.get('total_evaluations', 0)}",
            f"  Passed: {report.summary.get('passed', 0)}",
            f"  Failed: {report.summary.get('failed', 0)}",
            f"  Pass Rate: {report.summary.get('pass_rate', 0):.1%}",
            f"  Avg Score: {report.summary.get('avg_score', 0):.2f}",
            "",
            "Results:",
        ]

        for result in report.results:
            lines.append(self.format_result(result))

        for suite in report.suites:
            lines.append(f"\nSuite: {suite.test_id}")
            lines.append(f"  Overall Score: {suite.overall_score:.2f}")
            for result in suite.results:
                lines.append(f"    {self.format_result(result)}")

        output = "\n".join(lines)

        if output_path:
            with open(output_path, "w") as f:
                f.write(output)
            return output_path

        print(output)
        return output
