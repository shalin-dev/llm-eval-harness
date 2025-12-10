"""
HTML reporter for visual reports.

Generates standalone HTML reports with charts and interactive elements.
"""

from pathlib import Path
from typing import Optional

from llm_eval.evaluators.base import EvalResult, EvalStatus
from llm_eval.reporters.base import BaseReporter, EvalReport


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{title}</title>
    <style>
        :root {{
            --bg-color: #1a1a2e;
            --card-bg: #16213e;
            --text-color: #eee;
            --text-muted: #888;
            --success: #00d26a;
            --error: #ff6b6b;
            --warning: #feca57;
            --info: #54a0ff;
            --border: #333;
        }}

        * {{
            box-sizing: border-box;
            margin: 0;
            padding: 0;
        }}

        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Oxygen, Ubuntu, sans-serif;
            background: var(--bg-color);
            color: var(--text-color);
            line-height: 1.6;
            padding: 20px;
        }}

        .container {{
            max-width: 1200px;
            margin: 0 auto;
        }}

        header {{
            text-align: center;
            padding: 40px 0;
            border-bottom: 1px solid var(--border);
            margin-bottom: 30px;
        }}

        h1 {{
            font-size: 2.5rem;
            margin-bottom: 10px;
            background: linear-gradient(120deg, var(--info), var(--success));
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }}

        .subtitle {{
            color: var(--text-muted);
            font-size: 1.1rem;
        }}

        .meta {{
            display: flex;
            justify-content: center;
            gap: 30px;
            margin-top: 20px;
            color: var(--text-muted);
        }}

        .stats-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 20px;
            margin-bottom: 40px;
        }}

        .stat-card {{
            background: var(--card-bg);
            border-radius: 12px;
            padding: 24px;
            text-align: center;
            border: 1px solid var(--border);
        }}

        .stat-value {{
            font-size: 2.5rem;
            font-weight: bold;
            margin-bottom: 8px;
        }}

        .stat-label {{
            color: var(--text-muted);
            font-size: 0.9rem;
            text-transform: uppercase;
            letter-spacing: 1px;
        }}

        .stat-value.success {{ color: var(--success); }}
        .stat-value.error {{ color: var(--error); }}
        .stat-value.warning {{ color: var(--warning); }}
        .stat-value.info {{ color: var(--info); }}

        section {{
            background: var(--card-bg);
            border-radius: 12px;
            padding: 24px;
            margin-bottom: 24px;
            border: 1px solid var(--border);
        }}

        h2 {{
            font-size: 1.5rem;
            margin-bottom: 20px;
            padding-bottom: 10px;
            border-bottom: 1px solid var(--border);
        }}

        table {{
            width: 100%;
            border-collapse: collapse;
        }}

        th, td {{
            padding: 12px;
            text-align: left;
            border-bottom: 1px solid var(--border);
        }}

        th {{
            color: var(--text-muted);
            font-weight: 500;
            text-transform: uppercase;
            font-size: 0.8rem;
            letter-spacing: 1px;
        }}

        tr:hover {{
            background: rgba(255,255,255,0.02);
        }}

        .badge {{
            display: inline-block;
            padding: 4px 12px;
            border-radius: 20px;
            font-size: 0.8rem;
            font-weight: 500;
        }}

        .badge-passed {{ background: rgba(0,210,106,0.2); color: var(--success); }}
        .badge-failed {{ background: rgba(255,107,107,0.2); color: var(--error); }}
        .badge-warning {{ background: rgba(254,202,87,0.2); color: var(--warning); }}
        .badge-error {{ background: rgba(255,107,107,0.3); color: var(--error); }}

        .score-bar {{
            width: 100%;
            height: 8px;
            background: var(--border);
            border-radius: 4px;
            overflow: hidden;
        }}

        .score-bar-fill {{
            height: 100%;
            border-radius: 4px;
            transition: width 0.3s ease;
        }}

        .progress-container {{
            display: flex;
            align-items: center;
            gap: 10px;
        }}

        .progress-label {{
            min-width: 50px;
            text-align: right;
            font-weight: 500;
        }}

        .details {{
            margin-top: 10px;
            padding: 15px;
            background: rgba(0,0,0,0.2);
            border-radius: 8px;
            font-size: 0.9rem;
        }}

        .details pre {{
            white-space: pre-wrap;
            word-wrap: break-word;
        }}

        .collapsible {{
            cursor: pointer;
        }}

        .collapsible:hover {{
            background: rgba(255,255,255,0.05);
        }}

        footer {{
            text-align: center;
            padding: 40px 0;
            color: var(--text-muted);
            font-size: 0.9rem;
        }}

        footer a {{
            color: var(--info);
            text-decoration: none;
        }}
    </style>
</head>
<body>
    <div class="container">
        <header>
            <h1>{title}</h1>
            <p class="subtitle">{description}</p>
            <div class="meta">
                <span>Model: <strong>{model}</strong></span>
                <span>Generated: <strong>{timestamp}</strong></span>
            </div>
        </header>

        <div class="stats-grid">
            <div class="stat-card">
                <div class="stat-value info">{total_evaluations}</div>
                <div class="stat-label">Total Evaluations</div>
            </div>
            <div class="stat-card">
                <div class="stat-value success">{passed}</div>
                <div class="stat-label">Passed</div>
            </div>
            <div class="stat-card">
                <div class="stat-value error">{failed}</div>
                <div class="stat-label">Failed</div>
            </div>
            <div class="stat-card">
                <div class="stat-value warning">{pass_rate}</div>
                <div class="stat-label">Pass Rate</div>
            </div>
            <div class="stat-card">
                <div class="stat-value info">{avg_score}</div>
                <div class="stat-label">Avg Score</div>
            </div>
        </div>

        <section>
            <h2>Evaluation Results</h2>
            <table>
                <thead>
                    <tr>
                        <th>Evaluator</th>
                        <th>Status</th>
                        <th>Score</th>
                        <th>Message</th>
                    </tr>
                </thead>
                <tbody>
                    {results_rows}
                </tbody>
            </table>
        </section>

        {suites_section}

        <footer>
            <p>Generated by <a href="https://github.com/shalin-dev/llm-eval-harness">LLM Eval Harness</a></p>
            <p>Inspired by evaluation practices at Anthropic, OpenAI, and Scale AI</p>
        </footer>
    </div>

    <script>
        // Toggle details
        document.querySelectorAll('.collapsible').forEach(row => {{
            row.addEventListener('click', function() {{
                const details = this.nextElementSibling;
                if (details && details.classList.contains('details-row')) {{
                    details.style.display = details.style.display === 'none' ? 'table-row' : 'none';
                }}
            }});
        }});
    </script>
</body>
</html>
"""


class HTMLReporter(BaseReporter):
    """
    Reporter that generates HTML reports.

    Creates beautiful, standalone HTML reports with:
    - Summary statistics
    - Visual score indicators
    - Detailed results tables
    - Expandable details

    Example:
        >>> reporter = HTMLReporter()
        >>> reporter.generate(report, "report.html")
    """

    def __init__(
        self,
        include_details: bool = True,
        dark_mode: bool = True,
    ):
        """
        Initialize HTML reporter.

        Args:
            include_details: Whether to include detailed results
            dark_mode: Whether to use dark theme
        """
        self.include_details = include_details
        self.dark_mode = dark_mode

    def generate(self, report: EvalReport, output_path: Optional[str] = None) -> str:
        """
        Generate HTML report.

        Args:
            report: The evaluation report
            output_path: Path to write HTML file

        Returns:
            HTML string or file path if output_path provided
        """
        # Calculate summary
        if not report.summary:
            report.calculate_summary()

        summary = report.summary

        # Build results rows
        results_rows = self._build_results_rows(report.results)

        # Build suites section
        suites_section = self._build_suites_section(report.suites)

        # Fill template
        html = HTML_TEMPLATE.format(
            title=report.name,
            description=report.description or "LLM Evaluation Report",
            model=report.model or "Unknown",
            timestamp=report.timestamp.strftime("%Y-%m-%d %H:%M:%S"),
            total_evaluations=summary.get("total_evaluations", 0),
            passed=summary.get("passed", 0),
            failed=summary.get("failed", 0),
            pass_rate=f"{summary.get('pass_rate', 0):.1%}",
            avg_score=f"{summary.get('avg_score', 0):.2f}",
            results_rows=results_rows,
            suites_section=suites_section,
        )

        # Write to file
        if output_path:
            path = Path(output_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(html)
            return str(path)

        return html

    def _build_results_rows(self, results: list[EvalResult]) -> str:
        """Build HTML table rows for results."""
        rows = []
        for result in results:
            badge_class = self._get_badge_class(result.status)
            score_color = self._get_score_color(result.score)

            row = f"""
                <tr class="collapsible">
                    <td>{result.evaluator_name}</td>
                    <td><span class="badge {badge_class}">{result.status.value.upper()}</span></td>
                    <td>
                        <div class="progress-container">
                            <div class="score-bar">
                                <div class="score-bar-fill" style="width: {result.score * 100}%; background: {score_color}"></div>
                            </div>
                            <span class="progress-label">{result.score:.2f}</span>
                        </div>
                    </td>
                    <td>{result.message}</td>
                </tr>
            """
            rows.append(row)

            # Add details row (hidden by default)
            if self.include_details and result.details:
                import json

                details_json = json.dumps(result.details, indent=2)
                rows.append(f"""
                    <tr class="details-row" style="display: none;">
                        <td colspan="4">
                            <div class="details">
                                <pre>{details_json}</pre>
                            </div>
                        </td>
                    </tr>
                """)

        return "\n".join(rows)

    def _build_suites_section(self, suites: list) -> str:
        """Build HTML section for evaluation suites."""
        if not suites:
            return ""

        sections = []
        for suite in suites:
            results_html = self._build_results_rows(suite.results)
            status = "Passed" if suite.passed else "Failed"
            status_class = "success" if suite.passed else "error"

            section = f"""
                <section>
                    <h2>Suite: {suite.test_id}</h2>
                    <div class="stats-grid" style="margin-bottom: 20px;">
                        <div class="stat-card">
                            <div class="stat-value {status_class}">{status}</div>
                            <div class="stat-label">Status</div>
                        </div>
                        <div class="stat-card">
                            <div class="stat-value info">{suite.overall_score:.2f}</div>
                            <div class="stat-label">Overall Score</div>
                        </div>
                    </div>
                    <table>
                        <thead>
                            <tr>
                                <th>Evaluator</th>
                                <th>Status</th>
                                <th>Score</th>
                                <th>Message</th>
                            </tr>
                        </thead>
                        <tbody>
                            {results_html}
                        </tbody>
                    </table>
                </section>
            """
            sections.append(section)

        return "\n".join(sections)

    def _get_badge_class(self, status: EvalStatus) -> str:
        """Get CSS class for status badge."""
        return {
            EvalStatus.PASSED: "badge-passed",
            EvalStatus.FAILED: "badge-failed",
            EvalStatus.WARNING: "badge-warning",
            EvalStatus.ERROR: "badge-error",
            EvalStatus.SKIPPED: "badge-warning",
        }.get(status, "badge-warning")

    def _get_score_color(self, score: float) -> str:
        """Get color for score value."""
        if score >= 0.8:
            return "var(--success)"
        elif score >= 0.5:
            return "var(--warning)"
        else:
            return "var(--error)"

    def format_result(self, result: EvalResult) -> str:
        """Format a single result as HTML snippet."""
        badge_class = self._get_badge_class(result.status)
        return f"""
            <div style="padding: 10px; border: 1px solid #333; border-radius: 8px; margin: 5px 0;">
                <span class="badge {badge_class}">{result.status.value}</span>
                <strong>{result.evaluator_name}</strong>: {result.score:.2f}
                <p>{result.message}</p>
            </div>
        """
