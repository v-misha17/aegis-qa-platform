"""Self-contained Executive QA Dashboard generator powered by Jinja2."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from jinja2 import Environment, select_autoescape

from aegis_qa.plugins.base import RunSummary, TestRecord

CANONICAL_DOMAINS: tuple[str, ...] = (
    "unit",
    "web",
    "api",
    "mobile",
    "llm_eval",
    "ai_safety",
)


@dataclass
class DomainStats:
    """Aggregated test execution statistics for a single test domain."""

    domain: str
    total: int = 0
    passed: int = 0
    failed: int = 0
    skipped: int = 0
    duration_s: float = 0.0

    @property
    def pass_rate_pct(self) -> float:
        """Return domain pass rate percentage (0.0-100.0)."""
        if self.total <= 0:
            return 0.0
        return round((self.passed / self.total) * 100.0, 1)

    @property
    def status(self) -> str:
        """Return human-readable gate status for this domain."""
        if self.total == 0:
            return "NOT RUN"
        if self.failed > 0:
            return "FAILED"
        if self.passed == 0 and self.skipped > 0:
            return "SKIPPED"
        return "PASSED"


def _infer_domain(record: TestRecord) -> str:
    """Resolve a TestRecord's primary domain from its markers or nodeid path."""
    marker_set = set(record.markers)
    for domain in CANONICAL_DOMAINS:
        if domain in marker_set:
            return domain

    normalized = record.nodeid.replace(".", "/")
    for domain in CANONICAL_DOMAINS:
        if f"tests/{domain}" in normalized or f"/{domain}/" in normalized:
            return domain
    return "other"


def _build_domain_breakdown(records: list[TestRecord]) -> list[DomainStats]:
    """Group test records into canonical suite/marker domain statistics."""
    buckets: dict[str, DomainStats] = {
        domain: DomainStats(domain=domain) for domain in CANONICAL_DOMAINS
    }
    other_stats = DomainStats(domain="other")

    for record in records:
        domain = _infer_domain(record)
        stats = buckets[domain] if domain in buckets else other_stats
        stats.total += 1
        stats.duration_s += record.duration_s
        if record.outcome == "passed":
            stats.passed += 1
        elif record.outcome in {"failed", "error"}:
            stats.failed += 1
        elif record.outcome == "skipped":
            stats.skipped += 1

    ordered = [buckets[d] for d in CANONICAL_DOMAINS]
    if other_stats.total > 0:
        ordered.append(other_stats)
    return ordered


def _load_json_dict(path: Path | None) -> dict[str, Any] | None:
    """Read a JSON object from `path`, returning None if absent or invalid."""
    if path is None or not path.is_file():
        return None
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return loaded if isinstance(loaded, dict) else None


def _extract_promptfoo_metrics(path: Path | None) -> dict[str, Any]:
    """Extract normalized Promptfoo evaluation summary or mark as not run."""
    data = _load_json_dict(path)
    if data is None:
        return {"available": False, "status_text": "Not run in this invocation"}

    results_obj = data.get("results") if isinstance(data.get("results"), dict) else {}
    stats = results_obj.get("stats") if isinstance(results_obj.get("stats"), dict) else {}
    cases = results_obj.get("results") if isinstance(results_obj.get("results"), list) else []
    prompts = results_obj.get("prompts") if isinstance(results_obj.get("prompts"), list) else []

    if stats:
        successes = int(stats.get("successes", 0) or 0)
        failures = int(stats.get("failures", 0) or 0)
        errors = int(stats.get("errors", 0) or 0)
    else:
        successes = sum(
            1
            for item in cases
            if isinstance(item, dict)
            and isinstance(item.get("gradingResult"), dict)
            and bool(item["gradingResult"].get("pass"))
        )
        failures = len(cases) - successes
        errors = 0

    total = successes + failures + errors
    assert_pass = 0
    assert_fail = 0
    total_latency_ms = 0
    providers: list[str] = []

    for prompt in prompts:
        if not isinstance(prompt, dict):
            continue
        provider = prompt.get("provider")
        if isinstance(provider, str) and provider:
            providers.append(provider)
        metrics = prompt.get("metrics")
        if isinstance(metrics, dict):
            assert_pass += int(metrics.get("assertPassCount", 0) or 0)
            assert_fail += int(metrics.get("assertFailCount", 0) or 0)
            total_latency_ms += int(metrics.get("totalLatencyMs", 0) or 0)

    pass_rate_pct = round((successes / total) * 100.0, 1) if total > 0 else 0.0
    return {
        "available": True,
        "eval_id": str(data.get("evalId") or "unknown"),
        "timestamp": str(results_obj.get("timestamp") or ""),
        "providers": ", ".join(providers) if providers else "default",
        "total": total,
        "successes": successes,
        "failures": failures,
        "errors": errors,
        "pass_rate_pct": pass_rate_pct,
        "assert_pass": assert_pass,
        "assert_fail": assert_fail,
        "total_latency_ms": total_latency_ms,
    }


def _extract_langsmith_metrics(path: Path | None) -> dict[str, Any]:
    """Extract normalized LangSmith trace experiment summary or mark as not run."""
    data = _load_json_dict(path)
    if data is None:
        return {"available": False, "status_text": "Not run in this invocation"}

    runs = data.get("runs") if isinstance(data.get("runs"), list) else []
    raw_scores = data.get("mean_scores") if isinstance(data.get("mean_scores"), dict) else {}
    mean_scores = {
        str(k): round(float(v), 4) for k, v in raw_scores.items() if isinstance(v, int | float)
    }
    error_count = sum(1 for run in runs if isinstance(run, dict) and run.get("error"))
    dataset_size = int(data.get("dataset_size", len(runs)) or len(runs))

    return {
        "available": True,
        "experiment_name": str(data.get("experiment_name") or "aegis-rag-eval"),
        "mode": str(data.get("mode") or "local"),
        "dataset_size": dataset_size,
        "run_count": len(runs),
        "error_count": error_count,
        "mean_scores": mean_scores,
        "created_at": str(data.get("created_at") or ""),
    }


def _compute_safety_eval_gate(
    domains: list[DomainStats],
    promptfoo: dict[str, Any],
    langsmith: dict[str, Any],
) -> tuple[str, str]:
    """Compute overall Safety & Eval Gate status and descriptive subtitle."""
    by_name = {d.domain: d for d in domains}
    llm_stats = by_name.get("llm_eval", DomainStats(domain="llm_eval"))
    safety_stats = by_name.get("ai_safety", DomainStats(domain="ai_safety"))

    eval_tests_total = llm_stats.total + safety_stats.total
    eval_tests_failed = llm_stats.failed + safety_stats.failed
    pf_failed = (
        (promptfoo.get("failures", 0) + promptfoo.get("errors", 0))
        if promptfoo.get("available")
        else 0
    )
    ls_failed = langsmith.get("error_count", 0) if langsmith.get("available") else 0

    if eval_tests_failed > 0 or pf_failed > 0 or ls_failed > 0:
        return "FAILED", f"{eval_tests_failed + pf_failed + ls_failed} safety/eval issue(s)"

    if eval_tests_total > 0 or promptfoo.get("available") or langsmith.get("available"):
        parts: list[str] = []
        if eval_tests_total > 0:
            parts.append(f"{llm_stats.passed + safety_stats.passed}/{eval_tests_total} tests")
        if promptfoo.get("available"):
            parts.append(f"Promptfoo {promptfoo['successes']}/{promptfoo['total']}")
        if langsmith.get("available"):
            parts.append(f"LangSmith {langsmith['run_count']} traces")
        return "PASSED", " · ".join(parts)

    return "NOT RUN", "No llm_eval or ai_safety data in this run"


_DASHBOARD_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Aegis QA Platform — Executive Quality Dashboard</title>
  <style>
    :root {
      --bg: #0b1120;
      --surface: #111827;
      --surface-elevated: #1e293b;
      --border: #334155;
      --text: #f8fafc;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --pass: #22c55e;
      --pass-bg: rgba(34, 197, 94, 0.14);
      --fail: #ef4444;
      --fail-bg: rgba(239, 68, 68, 0.16);
      --skip: #f59e0b;
      --skip-bg: rgba(245, 158, 11, 0.15);
      --neutral: #64748b;
      --neutral-bg: rgba(100, 116, 139, 0.18);
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }
    .container {
      max-width: 1320px;
      margin: 0 auto;
      padding: 28px 24px 48px;
    }
    header {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: flex-end;
      gap: 16px;
      padding-bottom: 20px;
      border-bottom: 1px solid var(--border);
      margin-bottom: 24px;
    }
    .brand {
      font-size: 12px;
      text-transform: uppercase;
      letter-spacing: 0.12em;
      color: var(--accent);
      font-weight: 700;
      margin-bottom: 4px;
    }
    h1 {
      margin: 0;
      font-size: 26px;
      font-weight: 700;
      letter-spacing: -0.02em;
    }
    .meta {
      color: var(--muted);
      font-size: 13px;
      text-align: right;
    }
    .kpi-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
      gap: 16px;
      margin-bottom: 28px;
    }
    .kpi-card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 18px 20px;
    }
    .kpi-label {
      font-size: 12px;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--muted);
      margin-bottom: 8px;
      font-weight: 600;
    }
    .kpi-value {
      font-size: 28px;
      font-weight: 700;
      letter-spacing: -0.02em;
    }
    .kpi-sub {
      margin-top: 6px;
      font-size: 13px;
      color: var(--muted);
    }
    .section {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 20px 22px;
      margin-bottom: 24px;
    }
    .section h2 {
      margin: 0 0 14px;
      font-size: 17px;
      font-weight: 600;
    }
    .two-col {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(360px, 1fr));
      gap: 16px;
    }
    .subcard {
      background: var(--surface-elevated);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 16px 18px;
    }
    .subcard h3 {
      margin: 0 0 10px;
      font-size: 15px;
      font-weight: 600;
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 8px;
    }
    .kv-list {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 10px 16px;
      font-size: 13px;
    }
    .kv-label { color: var(--muted); display: block; font-size: 11px; text-transform: uppercase; }
    .kv-val { font-weight: 600; font-size: 14px; }
    .empty-note {
      color: var(--muted);
      font-style: italic;
      font-size: 14px;
      padding: 10px 0;
    }
    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 13px;
    }
    th, td {
      text-align: left;
      padding: 10px 12px;
      border-bottom: 1px solid var(--border);
      vertical-align: top;
    }
    th {
      font-size: 11px;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--muted);
      font-weight: 600;
      background: rgba(15, 23, 42, 0.55);
    }
    tr:last-child td { border-bottom: none; }
    .num { text-align: right; font-variant-numeric: tabular-nums; }
    .badge {
      display: inline-block;
      padding: 2px 9px;
      border-radius: 999px;
      font-size: 11px;
      font-weight: 700;
      letter-spacing: 0.04em;
      text-transform: uppercase;
    }
    .badge-pass { color: var(--pass); background: var(--pass-bg); }
    .badge-fail { color: var(--fail); background: var(--fail-bg); }
    .badge-skip { color: var(--skip); background: var(--skip-bg); }
    .badge-neutral { color: var(--muted); background: var(--neutral-bg); }
    .marker-pill {
      display: inline-block;
      padding: 2px 7px;
      margin: 1px 4px 1px 0;
      border-radius: 6px;
      font-size: 11px;
      background: rgba(56, 189, 248, 0.14);
      color: var(--accent);
      border: 1px solid rgba(56, 189, 248, 0.3);
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    }
    .nodeid {
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 12px;
      word-break: break-word;
    }
    .error-detail {
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 12px;
      color: #fca5a5;
      white-space: pre-wrap;
      word-break: break-word;
      max-width: 440px;
    }
    .filters {
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      align-items: center;
      margin-bottom: 14px;
    }
    .filters input, .filters select {
      background: var(--surface-elevated);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 7px 11px;
      font-size: 13px;
    }
    .filters input { min-width: 260px; flex: 1; }
    .filter-count { color: var(--muted); font-size: 13px; margin-left: auto; }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div>
        <div class="brand">Aegis QA Platform</div>
        <h1>Executive Quality Engineering Dashboard</h1>
      </div>
      <div class="meta">
        <div>Profile: <strong>{{ summary.profile }}</strong></div>
        <div>Generated: {{ generated_at_iso }}</div>
      </div>
    </header>

    <section class="kpi-grid" aria-label="Executive KPIs">
      <div class="kpi-card">
        <div class="kpi-label">Total Tests</div>
        <div class="kpi-value">{{ summary.total }}</div>
        <div class="kpi-sub">
          {{ summary.passed }} passed · {{ summary.failed }} failed · {{ summary.skipped }} skipped
        </div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Pass Rate</div>
        <div class="kpi-value">{{ "%.1f"|format(summary.pass_rate * 100) }}%</div>
        <div class="kpi-sub">Execution target: 100.0%</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Duration</div>
        <div class="kpi-value">{{ "%.2f"|format(summary.duration_s) }}s</div>
        <div class="kpi-sub">Session wall-clock time</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Profile</div>
        <div class="kpi-value">{{ summary.profile }}</div>
        <div class="kpi-sub">Active execution configuration</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Safety &amp; Eval Gate</div>
        <div class="kpi-value">
          {% if gate_status == "PASSED" %}
            <span class="badge badge-pass">PASSED</span>
          {% elif gate_status == "FAILED" %}
            <span class="badge badge-fail">FAILED</span>
          {% else %}
            <span class="badge badge-neutral">NOT RUN</span>
          {% endif %}
        </div>
        <div class="kpi-sub">{{ gate_detail }}</div>
      </div>
    </section>

    <section class="section">
      <h2>Domain Breakdown</h2>
      <table>
        <thead>
          <tr>
            <th>Domain</th>
            <th class="num">Total</th>
            <th class="num">Passed</th>
            <th class="num">Failed</th>
            <th class="num">Skipped</th>
            <th class="num">Pass Rate</th>
            <th class="num">Duration</th>
            <th>Status</th>
          </tr>
        </thead>
        <tbody>
          {% for d in domains %}
          <tr>
            <td><span class="marker-pill">{{ d.domain }}</span></td>
            <td class="num">{{ d.total }}</td>
            <td class="num">{{ d.passed }}</td>
            <td class="num">{{ d.failed }}</td>
            <td class="num">{{ d.skipped }}</td>
            <td class="num">
              {% if d.total > 0 %}{{ "%.1f"|format(d.pass_rate_pct) }}%{% else %}—{% endif %}
            </td>
            <td class="num">{{ "%.3f"|format(d.duration_s) }}s</td>
            <td>
              {% if d.status == "PASSED" %}
                <span class="badge badge-pass">PASSED</span>
              {% elif d.status == "FAILED" %}
                <span class="badge badge-fail">FAILED</span>
              {% elif d.status == "SKIPPED" %}
                <span class="badge badge-skip">SKIPPED</span>
              {% else %}
                <span class="badge badge-neutral">NOT RUN</span>
              {% endif %}
            </td>
          </tr>
          {% endfor %}
        </tbody>
      </table>
    </section>

    <section class="section">
      <h2>LLM Evaluation &amp; AI Safety Metrics</h2>
      <div class="two-col">
        <div class="subcard">
          <h3>
            <span>Promptfoo Red-Team &amp; Regression Suite</span>
            {% if promptfoo.available %}
              {% if promptfoo.failures + promptfoo.errors == 0 %}
                <span class="badge badge-pass">PASSED</span>
              {% else %}
                <span class="badge badge-fail">FAILED</span>
              {% endif %}
            {% else %}
              <span class="badge badge-neutral">NOT RUN</span>
            {% endif %}
          </h3>
          {% if promptfoo.available %}
            <div class="kv-list">
              <div>
                <span class="kv-label">Eval ID</span>
                <span class="kv-val">{{ promptfoo.eval_id }}</span>
              </div>
              <div>
                <span class="kv-label">Provider</span>
                <span class="kv-val">{{ promptfoo.providers }}</span>
              </div>
              <div>
                <span class="kv-label">Cases Passed</span>
                <span class="kv-val">
                  {{ promptfoo.successes }} / {{ promptfoo.total }}
                  ({{ "%.1f"|format(promptfoo.pass_rate_pct) }}%)
                </span>
              </div>
              <div>
                <span class="kv-label">Assertions</span>
                <span class="kv-val">
                  {{ promptfoo.assert_pass }} passed / {{ promptfoo.assert_fail }} failed
                </span>
              </div>
              <div>
                <span class="kv-label">Total Latency</span>
                <span class="kv-val">{{ promptfoo.total_latency_ms }} ms</span>
              </div>
              <div>
                <span class="kv-label">Errors / Failures</span>
                <span class="kv-val">
                  {{ promptfoo.failures }} failed / {{ promptfoo.errors }} errors
                </span>
              </div>
            </div>
          {% else %}
            <div class="empty-note">{{ promptfoo.status_text }}</div>
          {% endif %}
        </div>

        <div class="subcard">
          <h3>
            <span>LangSmith Trace &amp; Evaluator Experiment</span>
            {% if langsmith.available %}
              {% if langsmith.error_count == 0 %}
                <span class="badge badge-pass">PASSED</span>
              {% else %}
                <span class="badge badge-fail">FAILED</span>
              {% endif %}
            {% else %}
              <span class="badge badge-neutral">NOT RUN</span>
            {% endif %}
          </h3>
          {% if langsmith.available %}
            <div class="kv-list">
              <div>
                <span class="kv-label">Experiment</span>
                <span class="kv-val">{{ langsmith.experiment_name }}</span>
              </div>
              <div>
                <span class="kv-label">Mode / Traces</span>
                <span class="kv-val">
                  {{ langsmith.mode }} ({{ langsmith.run_count }} / {{ langsmith.dataset_size }})
                </span>
              </div>
              {% for metric_name, metric_val in langsmith.mean_scores.items() %}
                <div>
                  <span class="kv-label">{{ metric_name }}</span>
                  <span class="kv-val">{{ "%.2f"|format(metric_val) }}</span>
                </div>
              {% endfor %}
              <div>
                <span class="kv-label">Trace Errors</span>
                <span class="kv-val">{{ langsmith.error_count }}</span>
              </div>
            </div>
          {% else %}
            <div class="empty-note">{{ langsmith.status_text }}</div>
          {% endif %}
        </div>
      </div>
    </section>

    <section class="section">
      <h2>Test Execution Results</h2>
      <div class="filters">
        <input
          id="search-input"
          type="search"
          placeholder="Filter by nodeid or error message..."
          aria-label="Filter test records"
        />
        <select id="outcome-filter" aria-label="Filter by outcome">
          <option value="all">All outcomes</option>
          <option value="passed">Passed</option>
          <option value="failed">Failed</option>
          <option value="error">Error</option>
          <option value="skipped">Skipped</option>
        </select>
        <select id="domain-filter" aria-label="Filter by domain">
          <option value="all">All domains</option>
          {% for d in domains %}
            <option value="{{ d.domain }}">{{ d.domain }}</option>
          {% endfor %}
        </select>
        <span class="filter-count" id="visible-count">
          Showing {{ rows|length }} of {{ rows|length }} tests
        </span>
      </div>
      <table>
        <thead>
          <tr>
            <th>Node ID</th>
            <th>Markers</th>
            <th>Outcome</th>
            <th class="num">Duration</th>
            <th>Error Details</th>
          </tr>
        </thead>
        <tbody id="results-body">
          {% for row in rows %}
          <tr
            data-outcome="{{ row.outcome }}"
            data-domain="{{ row.domain }}"
            data-search="{{ row.search_blob }}"
          >
            <td class="nodeid">{{ row.nodeid }}</td>
            <td>
              {% if row.markers %}
                {% for marker in row.markers %}
                  <span class="marker-pill">{{ marker }}</span>
                {% endfor %}
              {% else %}
                <span class="badge badge-neutral">none</span>
              {% endif %}
            </td>
            <td>
              {% if row.outcome == "passed" %}
                <span class="badge badge-pass">passed</span>
              {% elif row.outcome in ["failed", "error"] %}
                <span class="badge badge-fail">{{ row.outcome }}</span>
              {% else %}
                <span class="badge badge-skip">{{ row.outcome }}</span>
              {% endif %}
            </td>
            <td class="num">{{ "%.4f"|format(row.duration_s) }}s</td>
            <td>
              {% if row.error_message %}
                <div class="error-detail">{{ row.error_message }}</div>
              {% else %}
                <span style="color: var(--muted);">—</span>
              {% endif %}
            </td>
          </tr>
          {% else %}
          <tr>
            <td colspan="5" class="empty-note">No test records available in this summary.</td>
          </tr>
          {% endfor %}
        </tbody>
      </table>
    </section>
  </div>

  <script>
    (function () {
      const searchInput = document.getElementById("search-input");
      const outcomeSelect = document.getElementById("outcome-filter");
      const domainSelect = document.getElementById("domain-filter");
      const tbody = document.getElementById("results-body");
      const countEl = document.getElementById("visible-count");
      if (!tbody) return;
      const rows = Array.from(tbody.querySelectorAll("tr[data-outcome]"));

      function applyFilters() {
        const query = (searchInput.value || "").trim().toLowerCase();
        const outcome = outcomeSelect.value;
        const domain = domainSelect.value;
        let visible = 0;

        for (const row of rows) {
          const matchesOutcome = outcome === "all" || row.dataset.outcome === outcome;
          const matchesDomain = domain === "all" || row.dataset.domain === domain;
          const matchesQuery = !query || (row.dataset.search || "").includes(query);
          const show = matchesOutcome && matchesDomain && matchesQuery;
          row.style.display = show ? "" : "none";
          if (show) visible += 1;
        }
        if (countEl) {
          countEl.textContent = `Showing ${visible} of ${rows.length} tests`;
        }
      }

      searchInput.addEventListener("input", applyFilters);
      outcomeSelect.addEventListener("change", applyFilters);
      domainSelect.addEventListener("change", applyFilters);
    })();
  </script>
</body>
</html>
"""


def render_executive_dashboard(
    summary: RunSummary,
    output_path: Path,
    promptfoo_path: Path | None = None,
    langsmith_path: Path | None = None,
) -> Path:
    """Render a self-contained Jinja2 Executive QA Dashboard HTML report."""
    domains = _build_domain_breakdown(summary.records)
    promptfoo = _extract_promptfoo_metrics(promptfoo_path)
    langsmith = _extract_langsmith_metrics(langsmith_path)
    gate_status, gate_detail = _compute_safety_eval_gate(domains, promptfoo, langsmith)

    rows = [
        {
            "nodeid": rec.nodeid,
            "markers": rec.markers,
            "outcome": rec.outcome,
            "duration_s": rec.duration_s,
            "error_message": rec.error_message,
            "domain": _infer_domain(rec),
            "search_blob": (
                f"{rec.nodeid} {' '.join(rec.markers)} {rec.error_message or ''}".lower()
            ),
        }
        for rec in summary.records
    ]

    env = Environment(autoescape=select_autoescape(default=True, default_for_string=True))
    template = env.from_string(_DASHBOARD_TEMPLATE)
    rendered = template.render(
        summary=summary,
        generated_at_iso=summary.generated_at.isoformat(),
        domains=domains,
        promptfoo=promptfoo,
        langsmith=langsmith,
        gate_status=gate_status,
        gate_detail=gate_detail,
        rows=rows,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(rendered, encoding="utf-8")
    return output_path
