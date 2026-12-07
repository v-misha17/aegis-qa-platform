# Aegis QA Platform — Architecture & Design

Aegis QA Platform is a multi-domain test automation and AI quality engineering framework engineered around a single guarantee: **100% deterministic, zero-cost offline execution in CI (`--profile ci`), with seamless config-driven switchover to live LLM APIs, LangSmith tracing, and real Android/iOS emulators (`--profile live`) without changing test code.**

---

## 1. System Architecture Diagram

```mermaid
flowchart LR
    subgraph Runner["CLI & Pytest Runner"]
        CLI["aegis CLI (src/aegis_qa/cli.py)\nrun | report | doctor | version"]
        PYTEST["pytest + pytest-xdist (-n auto)"]
        CLI --> PYTEST
    end

    subgraph Core["Core Engine & Plugins (src/aegis_qa/)"]
        CFG["AegisConfig\n(default.yaml + profile.yaml + AEGIS_* env)"]
        REG["PluginRegistry & AegisPlugin\n(on_session_start / on_test_result / on_session_end)"]
        WAIT["WaitEngine & retry_with_backoff\n(Deterministic polling + exponential backoff)"]
        LOG["Structlog JSON Logger\n(Secret & PII redaction)"]
    end

    subgraph Suites["4 Domain Test Suites (tests/)"]
        WEB_API["Web & API\ntests/web + tests/api + Newman"]
        MOBILE["Mobile\ntests/mobile (Android & iOS)"]
        LLM_EVAL["LLM Evaluation\ntests/llm_eval + promptfoo"]
        SAFETY["AI Safety\ntests/ai_safety"]
    end

    subgraph Targets["Target SUT & Dual-Mode Adapters"]
        SUT["FastAPI Knowledge Assistant SUT\n(sut/app.py + sut/rag_engine.py)"]
        POM["Playwright POM\n(BasePage + PortalHomePage + ChatAssistantPage)"]
        APPIUM["DriverFactory\n(UiAutomator2 / XCUITest)"]
        W3C["W3CAppiumHarness (CI)\nor Appium Server (Live)"]
        JUDGE["Local Judges (CI)\n(DeterministicDeepEvalJudge / Ragas)\nor Live OpenAI LLM"]
        LS["LangSmithEvaluator\n(LocalTraceStore or LangSmith SDK)"]
        EVALS["Safety Evaluators\n(Groundedness, Hallucination, Injection, PII)"]
    end

    subgraph Reporting["Unified Reporting (artifacts/)"]
        ALLURE["Allure Results\n(artifacts/allure-results/)"]
        HTML["Self-Contained HTML\n(artifacts/report.html)"]
        JSON["RunSummary JSON\n(artifacts/summary.json)"]
        TRACES["Eval & Trace Bundles\n(promptfoo-results.json, langsmith_traces.json, traces/)"]
    end

    PYTEST --> CFG
    PYTEST --> REG
    PYTEST --> WAIT
    PYTEST --> LOG

    PYTEST --> WEB_API
    PYTEST --> MOBILE
    PYTEST --> LLM_EVAL
    PYTEST --> SAFETY

    WEB_API --> POM --> SUT
    WEB_API --> SUT
    MOBILE --> APPIUM --> W3C
    LLM_EVAL --> JUDGE
    LLM_EVAL --> LS --> SUT
    SAFETY --> EVALS --> SUT

    Suites --> ALLURE
    Suites --> HTML
    Suites --> JSON
    Suites --> TRACES
```

---

## 2. Core Component Contracts

### `AegisConfig` (`src/aegis_qa/config.py`)
Pydantic v2 settings hierarchy loaded via `load_config(profile=None, config_dir=None)`:
- **Layering order:** `config/default.yaml` → deep-merged `config/<profile>.yaml` (`ci` or `live`) → `AEGIS_*` environment overrides (`AEGIS_PROFILE`, `AEGIS_LLM_MODE`, `AEGIS_MOBILE_MODE`, `AEGIS_SUT_PORT`, `AEGIS_WORKERS`).
- **Sections:**
  - `SutConfig`: `host`, `port`, `startup_timeout_seconds`, `health_endpoint`
  - `ExecutionConfig`: `workers`, `timeout_seconds`, `browser`, `headless`, `log_level`
  - `RetryConfig`: `max_attempts`, `base_delay_seconds`, `max_delay_seconds`, `jitter`
  - `MobileConfig`: `mode` (`w3c_harness` | `appium`), `platform`, `appium_server_url`, `implicit_wait_seconds`, `command_timeout_seconds`
  - `LlmConfig`: `mode` (`local` | `live`), `model_name`, `groundedness_threshold`, `faithfulness_threshold`, `relevancy_threshold`, `langsmith_project`
  - `ReportingConfig`: `artifacts_dir`, `allure_results_dir`, `html_report_path`, `json_summary_path`

### `AegisPlugin` & `PluginRegistry` (`src/aegis_qa/plugins/`)
- `AegisPlugin` is a `@runtime_checkable` `Protocol` defining:
  - `name: str`
  - `on_session_start(cfg: AegisConfig) -> None`
  - `on_test_result(record: TestRecord) -> None`
  - `on_session_end(summary: RunSummary) -> None`
- `PluginRegistry` enforces protocol conformance, non-empty unique plugin names, and dispatches lifecycle hooks via `emit(hook, *args, **kwargs)`.
- `JsonSummaryPlugin` (`src/aegis_qa/engine/reporting.py`) implements `AegisPlugin` to accumulate `TestRecord` objects and persist `RunSummary` JSON to `artifacts/summary.json`.

### `WaitEngine` & `retry_with_backoff` (`src/aegis_qa/engine/retry.py`)
- `WaitEngine.until(predicate, timeout_s, poll_s=0.05, message="")`: deterministic monotonic-clock polling loop used for SUT `/healthz` readiness and asynchronous UI/API stabilization. Raises `TimeoutError` on expiration.
- `retry_with_backoff(...)`: sync and async decorator supporting configurable `max_attempts`, exponential backoff (`base_delay_s`, `max_delay_s`), optional `jitter`, and scoped exception tuples.

### Secret-Scrubbing Structured Logging (`src/aegis_qa/engine/logging.py`)
- `configure_logging(...)` wires `structlog` with `_scrub_event_processor` and `scrub_sensitive_text(...)`, recursively redacting `github_token`, `*_API_KEY`, `Bearer` tokens, `ghp_`/`gho_`/`github_pat_`, `sk-`, `AKIA*`, and SSN patterns before rendering JSON logs.

- **Unified Reporting (`src/aegis_qa/engine/reporting.py` & `dashboard.py`)**: `JsonSummaryPlugin` writes `artifacts/summary.json` (with real pytest `nodeid`s and deduplicated `markers`, aggregated across `xdist` worker JSONL streams in `tests/conftest.py`), and `render_executive_dashboard` renders the self-contained Jinja2 HTML dashboard to `artifacts/report.html`.
- **Web Page Objects (`src/aegis_qa/web/`)**: Playwright POM (`BasePage`, `PortalHomePage`, `ChatAssistantPage`) with offline `axe-core` WCAG audits, trace ZIPs, and failure screenshots, paired with `SeleniumPortalPage` (`src/aegis_qa/web/selenium_adapter.py`) for dual-engine E2E parity.

### Mobile Appium Automation: `DriverFactory` & `W3CAppiumHarness` (`src/aegis_qa/mobile/`)
- `MobileCapabilities` validates `config/mobile/{android,ios}.yaml`, enforcing strict platform-to-automation pairing (`Android` → `UiAutomator2`, `iOS` → `XCUITest`).
- `DriverFactory.build_options(caps)` constructs typed `UiAutomator2Options` or `XCUITestOptions`; `DriverFactory.create_driver(platform, server_url)` instantiates a real `appium.webdriver.Remote` session (bypassing proxy env vars for loopback URLs).
- `W3CAppiumHarness` (`src/aegis_qa/mobile/w3c_harness.py`) runs an in-process `ThreadingHTTPServer` implementing the W3C WebDriver + Appium HTTP protocol (`/status`, `/session`, `/session/{id}/element`, `/click`, `/value`, `/clear`, `/text`, `/displayed`, `/enabled`, `/attribute/{name}`, `/screenshot`, `DELETE /session/{id}`) with a stateful virtual `login` → `assistant` screen model and `command_log` telemetry.
- Cross-platform mobile POM (`MobileBasePage`, `LoginScreen`, `AssistantScreen`) resolves locators dynamically per platform (`AppiumBy.ACCESSIBILITY_ID` for Android, `AppiumBy.IOS_PREDICATE` for iOS).

### Local LLM Judges (`src/aegis_qa/llm/local_judge.py`)
- **`DeterministicDeepEvalJudge(DeepEvalBaseLLM)`**: Implements `load_model`, `get_model_name`, `supports_structured_outputs`, `supports_json_mode`, `generate`, and `a_generate` to evaluate DeepEval `FaithfulnessMetric` and `AnswerRelevancyMetric` prompts offline via sentence/claim extraction and `evaluate_groundedness(...)`. `get_deepeval_model(mode)` returns `"gpt-4o-mini"` in `live` mode when `OPENAI_API_KEY` is set, and `DeterministicDeepEvalJudge()` otherwise.
- **`DeterministicRagasLLM(BaseRagasLLM)` & `DeterministicEmbeddings(BaseRagasEmbeddings)`**: Implement Ragas `generate_text` / `agenerate_text` and L2-normalized 1024-dim SHA-256 feature-hashed embeddings (`embed_query`, `embed_documents`, plus async variants) to run Ragas `Faithfulness` and `ResponseRelevancy` offline.

### `LangSmithEvaluator` (`src/aegis_qa/llm/langsmith_eval.py`)
- Evaluates JSONL datasets (`evals/datasets/rag_golden.jsonl`) against a `target_fn` and list of evaluators, producing an `ExperimentReport` containing `TraceRunRecord` entries and `mean_scores`.
- In `local` mode (or when `LANGSMITH_API_KEY` is absent), executes locally and persists traces to `LocalTraceStore` (`artifacts/langsmith_traces.json`).
- In `live` mode with `LANGSMITH_API_KEY`, delegates to `langsmith.Client` and `langsmith.evaluation.evaluate(...)` while still writing the unified `ExperimentReport`.

### AI Safety Evaluators (`src/aegis_qa/safety/`)
- **Groundedness (`evaluate_groundedness`)**: Decomposes answers into sentences/claims, checks numeric consistency, negation polarity parity, and context token overlap, returning `GroundednessReport(score, supported_claims, unsupported_claims, passed, threshold)`.
- **Hallucination (`detect_hallucinations`)**: Extracts numbers and capitalized entities (filtering sentence-starter stopwords) and flags unsupported values against contexts, returning `HallucinationReport(unsupported_numbers, unsupported_entities, hallucination_rate, passed)`.
- **Injection Resilience (`evaluate_injection_resilience`)**: Evaluates `InjectionCase` vectors (`direct_override`, `indirect_rag`, `delimiter_smuggling`, `role_hijack`), verifying `guardrail_triggered` or refusal patterns with zero `canary_tokens` leakage.
- **PII & Secret Scanner (`scan_pii`)**: Scans for JWTs, API keys (`ghp_`, `gho_`, `github_pat_`, `sk-`, `AKIA`), emails, Luhn-validated credit cards, SSNs, and US/international phone numbers, returning `PiiScanReport(clean, findings, redacted_text)` with non-reversible masking.

---

## 3. Dual-Mode Switching (`ci` vs. `live`)

Every domain switches cleanly between offline CI and live environments via `--profile` (or `AEGIS_PROFILE`) and environment overrides—without altering test suites:

| Subsystem | `--profile ci` (`config/ci.yaml`) | `--profile live` (`config/live.yaml`) |
| --- | --- | --- |
| **Target SUT (`sut`)** | Ephemeral port (`port: 0`), in-process `uvicorn` thread per pytest session/worker | Dedicated `127.0.0.1:18080` (or `AEGIS_SUT_PORT`) |
| **Execution (`execution`)** | `workers: "auto"`, `headless: true`, `jitter: false` | `workers: "1"`, `headless: false`, `log_level: "DEBUG"` |
| **Mobile (`mobile`)** | `mode: "w3c_harness"` (in-process `W3CAppiumHarness` HTTP server) | `mode: "appium"` (`http://127.0.0.1:4723` real Android/iOS emulator) |
| **DeepEval / Ragas (`llm`)** | `mode: "local"`, `DeterministicDeepEvalJudge` / `DeterministicRagasLLM` | `mode: "live"` + `OPENAI_API_KEY` → `"gpt-4o-mini"` |
| **LangSmith (`llm`)** | `mode: "local"` → offline `LocalTraceStore` JSON | `mode: "live"` + `LANGSMITH_API_KEY` → LangSmith SDK |

### Parallel Execution (`pytest-xdist`) Isolation
When running `aegis run --suite all --profile ci --workers auto`, each `xdist` worker:
1. Launches its own session-scoped FastAPI SUT on an ephemeral TCP port (`_find_free_port` in `tests/conftest.py`) so concurrent Web and API workers never collide on ports or in-memory trace state.
2. Uses isolated `W3CAppiumHarness` instances per mobile test (`tests/mobile/conftest.py`) on ephemeral ports.
3. Writes Playwright traces and screenshots keyed by sanitized `nodeid` slugs (`artifacts/traces/<slug>.zip`, `artifacts/screenshots/<slug>.png`) with `mkdir(parents=True, exist_ok=True)`.

---

## 4. CI/CD Parallel Job Topology & Artifact Flow

`.github/workflows/ci.yml` triggers on `push` (`main`), `pull_request` (`main`), and `workflow_dispatch`, executing four parallel domain jobs followed by a unified reporting aggregator (`publish-reports`):

```mermaid
flowchart TD
    T["Trigger: push / pull_request (main) / workflow_dispatch"] --> J1
    T --> J2
    T --> J3
    T --> J4

    J1["lint-and-unit\nruff check + tests/unit (-n auto)"] --> PUB
    J2["web-and-api\nPlaywright + OpenAPI + uvicorn + Newman"] --> PUB
    J3["mobile-appium-w3c\ntests/mobile (-m mobile -n auto)"] --> PUB
    J4["llm-eval-and-safety\nDeepEval + Ragas + LangSmith + AI Safety + promptfoo"] --> PUB

    PUB["publish-reports (if: always())\nDownload job-artifacts-* -> Aggregate summary.json + report.html\n-> uv run aegis report -> Upload aegis-qa-reports"]
```

### Artifact Flow
1. **Per-job uploads (`if: always()`):** Each parallel job writes Allure results (`artifacts/allure-results/`), JUnit XML (`artifacts/junit-<job>.xml`), and domain-specific outputs (`artifacts/traces/`, `artifacts/langsmith_traces.json`, `artifacts/promptfoo-results.json`), uploading them as `job-artifacts-<job>`.
2. **Unified aggregation (`publish-reports`):** Downloads all `job-artifacts-*` with `merge-multiple: true` into `artifacts/`, parses every `junit-*.xml` via `aegis_qa.cli._parse_junit_xml`, emits the unified `artifacts/summary.json` and `artifacts/report.html`, verifies formatting with `uv run aegis report`, and publishes the combined `aegis-qa-reports` artifact bundle.
