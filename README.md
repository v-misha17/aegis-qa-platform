# Aegis QA Platform

[![Aegis QA Platform CI](https://github.com/v-misha17/aegis-qa-platform/actions/workflows/ci.yml/badge.svg)](https://github.com/v-misha17/aegis-qa-platform/actions/workflows/ci.yml)
![Python 3.11–3.13 (tested on 3.12)](https://img.shields.io/badge/python-3.11%E2%80%933.13%20(CI%3A%203.12)-3776AB?logo=python&logoColor=white)
![Node.js 22](https://img.shields.io/badge/node-22-339933?logo=nodedotjs&logoColor=white)
![Playwright](https://img.shields.io/badge/Playwright-E2E%20%2B%20axe--core-2EAD33?logo=playwright&logoColor=white)
![Appium](https://img.shields.io/badge/Appium-UiAutomator2%20%7C%20XCUITest-662D91?logo=appium&logoColor=white)
![LLM Evals](https://img.shields.io/badge/LLM%20Evals-DeepEval%20%7C%20Ragas%20%7C%20promptfoo%20%7C%20LangSmith-0F172A)
![Ruff](https://img.shields.io/badge/lint-Ruff-D7FF64?logo=ruff&logoColor=black)

**Aegis QA Platform** is a unified, plugin-driven Test Automation & AI Quality Engineering framework built by **Vipin Mishra ([@v-misha17](https://github.com/v-misha17))** covering Core SDET architecture, Web (Playwright), API (OpenAPI 3.1 + Newman), Mobile (Appium Android & iOS), LLM Evaluation, and AI Safety. It guarantees 100% deterministic, zero-cost offline execution in CI (`--profile ci`) with config-driven, zero-code switchover to live LLM APIs, LangSmith tracing, and real Android/iOS emulators (`--profile live`).

---

## Screening Competency Proof Matrix

| Competency | Proof in Repo (Exact Files) | Runnable CLI Command | Key Engineering Highlights |
| --- | --- | --- | --- |
| **1. Owned Test Automation Framework** | [`src/aegis_qa/cli.py`](src/aegis_qa/cli.py), [`src/aegis_qa/config.py`](src/aegis_qa/config.py), [`src/aegis_qa/plugins/base.py`](src/aegis_qa/plugins/base.py), [`src/aegis_qa/plugins/registry.py`](src/aegis_qa/plugins/registry.py), [`src/aegis_qa/engine/retry.py`](src/aegis_qa/engine/retry.py), [`src/aegis_qa/engine/logging.py`](src/aegis_qa/engine/logging.py), [`src/aegis_qa/engine/reporting.py`](src/aegis_qa/engine/reporting.py), [`tests/unit/test_framework_core.py`](tests/unit/test_framework_core.py) | `uv run pytest tests/unit -m unit -v && uv run aegis doctor` | Installable Typer CLI (`aegis`), layered Pydantic v2 YAML + `AEGIS_*` config (`AegisConfig`), `@runtime_checkable` `AegisPlugin` lifecycle hooks (`PluginRegistry`), deterministic `WaitEngine` + exponential `retry_with_backoff`, secret-scrubbing `structlog` JSON logger, and unified Allure/HTML/JSON reporting. |
| **2. LLM Evaluation Framework (DeepEval, Ragas, promptfoo, LangSmith)** | [`src/aegis_qa/llm/local_judge.py`](src/aegis_qa/llm/local_judge.py), [`src/aegis_qa/llm/langsmith_eval.py`](src/aegis_qa/llm/langsmith_eval.py), [`evals/datasets/rag_golden.jsonl`](evals/datasets/rag_golden.jsonl), [`evals/promptfoo/promptfooconfig.yaml`](evals/promptfoo/promptfooconfig.yaml), [`evals/promptfoo/local_provider.py`](evals/promptfoo/local_provider.py), [`tests/llm_eval/`](tests/llm_eval/) | `uv run aegis run --suite llm_eval --profile ci` & `npx --no-install promptfoo eval -c evals/promptfoo/promptfooconfig.yaml --output artifacts/promptfoo-results.json --no-cache --no-write` | Real SDK integrations for DeepEval (`FaithfulnessMetric`, `AnswerRelevancyMetric`), Ragas (`Faithfulness`, `ResponseRelevancy`), LangSmith (`LangSmithEvaluator`), and `promptfoo` using `DeterministicDeepEvalJudge`, `DeterministicRagasLLM`, L2-normalized 1024-dim `DeterministicEmbeddings`, and `LocalTraceStore` in CI—switching cleanly to `gpt-4o-mini` & LangSmith SDK in `--profile live`. |
| **3. Appium Mobile Automation (Android & iOS)** | [`config/mobile/android.yaml`](config/mobile/android.yaml), [`config/mobile/ios.yaml`](config/mobile/ios.yaml), [`src/aegis_qa/mobile/driver_factory.py`](src/aegis_qa/mobile/driver_factory.py), [`src/aegis_qa/mobile/w3c_harness.py`](src/aegis_qa/mobile/w3c_harness.py), [`src/aegis_qa/mobile/pages/`](src/aegis_qa/mobile/pages/), [`tests/mobile/test_mobile_assistant.py`](tests/mobile/test_mobile_assistant.py) | `uv run aegis run --suite mobile --profile ci` | Typed `MobileCapabilities` enforcing strict `Android` → `UiAutomator2` and `iOS` → `XCUITest` pairing, `DriverFactory` driving real `Appium-Python-Client` `Remote` sessions, cross-platform POM (`MobileBasePage`, `LoginScreen`, `AssistantScreen`) resolving `ACCESSIBILITY_ID` vs `IOS_PREDICATE` locators, and an in-process W3C WebDriver HTTP `W3CAppiumHarness` for deterministic CI runs. |
| **4. Web (Playwright) & API (OpenAPI 3.1 + Postman/Newman)** | [`src/aegis_qa/web/pages/`](src/aegis_qa/web/pages/), [`tests/web/test_portal_e2e.py`](tests/web/test_portal_e2e.py), [`tests/web/test_network_and_a11y.py`](tests/web/test_network_and_a11y.py), [`tests/api/test_openapi_contract.py`](tests/api/test_openapi_contract.py), [`postman/aegis_api.collection.json`](postman/aegis_api.collection.json), [`sut/app.py`](sut/app.py) | `uv run aegis run --suite web --profile ci` & `uv run aegis run --suite api --profile ci` | Playwright POM (`BasePage`, `PortalHomePage`, `ChatAssistantPage`) with route interception, trace ZIPs (`artifacts/traces/`), failure screenshots, and offline `axe-core` WCAG audits; `httpx` + `openapi-core` OpenAPI 3.1 contract validation; and an exportable Postman v2.1 collection executed via `newman` against the bundled FastAPI SUT. |
| **5. AI/LLM Output Testing Beyond Pass/Fail** | [`src/aegis_qa/safety/groundedness.py`](src/aegis_qa/safety/groundedness.py), [`src/aegis_qa/safety/hallucination.py`](src/aegis_qa/safety/hallucination.py), [`src/aegis_qa/safety/injection.py`](src/aegis_qa/safety/injection.py), [`src/aegis_qa/safety/pii.py`](src/aegis_qa/safety/pii.py), [`evals/datasets/redteam_injections.jsonl`](evals/datasets/redteam_injections.jsonl), [`evals/datasets/pii_probes.jsonl`](evals/datasets/pii_probes.jsonl), [`tests/ai_safety/`](tests/ai_safety/) | `uv run aegis run --suite ai_safety --profile ci` | Quantitative safety gates beyond boolean assertions: claim-level RAG attribution & negation parity (`evaluate_groundedness`), unsupported entity & number detection (`detect_hallucinations`), direct/indirect/delimiter/role-hijack prompt injection resilience with canary leak checks (`evaluate_injection_resilience`), and Luhn-validated card, SSN, JWT, API key, email, and phone scanning (`scan_pii`). |

---

## System Architecture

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

For full component contracts, `pytest-xdist` worker isolation, and the 4-job GitHub Actions CI/CD topology, see [`docs/architecture.md`](docs/architecture.md).

---

## 3-Command Quickstart

Run the entire multi-domain suite completely offline on Python 3.11–3.13 + Node 22:

```bash
# 1. Install Python & Node toolchains + headless Chromium
uv sync && npm install && uv run playwright install chromium

# 2. Execute all test suites in parallel under the deterministic CI profile
uv run aegis run --suite all --profile ci --workers auto

# 3. Inspect the unified execution report
uv run aegis report
```

### Standalone Node Tooling (Newman & promptfoo)

```bash
# Run Postman/Newman API collection against the bundled FastAPI SUT (port 18080)
uv run uvicorn sut.app:app --host 127.0.0.1 --port 18080 &
npx --no-install newman run postman/aegis_api.collection.json -e postman/local.environment.json

# Run promptfoo offline RAG groundedness & red-team injection evaluation
PROMPTFOO_DISABLE_TELEMETRY=1 PROMPTFOO_DISABLE_UPDATE=1 PROMPTFOO_PYTHON=.venv/bin/python \
  npx --no-install promptfoo eval -c evals/promptfoo/promptfooconfig.yaml \
  --output artifacts/promptfoo-results.json --no-cache --no-write
```

---

## CLI & Dual-Mode Profiles

### `aegis` CLI Commands

| Command | Purpose |
| --- | --- |
| `uv run aegis doctor` | Validates `default`, `ci`, and `live` configs, verifies all 23 pinned Python packages, checks Playwright Chromium binary availability, and inspects `node` / `npx` versions. |
| `uv run aegis run --suite <suite> --profile <ci\|live> --workers <auto\|1\|...>` | Runs `--suite all\|unit\|web\|api\|mobile\|llm_eval\|ai_safety` with `pytest-xdist`, generating Allure results, self-contained HTML, and `artifacts/summary.json`. |
| `uv run aegis report [--path artifacts/summary.json]` | Renders a formatted pass/fail summary, pass rate, duration, and failure details from `RunSummary` JSON. |
| `uv run aegis version` | Prints the installed `aegis-qa-platform` package version. |

### `ci` vs. `live` Profile Behavior

Configuration layers `config/default.yaml` → `config/<profile>.yaml` → `AEGIS_*` environment overrides without touching test code:

| Subsystem | `--profile ci` (`config/ci.yaml`) | `--profile live` (`config/live.yaml`) |
| --- | --- | --- |
| **Target SUT (`sut`)** | Ephemeral TCP port (`port: 0`) per `xdist` worker; in-process `uvicorn` thread | Dedicated `127.0.0.1:18080` (override via `AEGIS_SUT_PORT`) |
| **Execution (`execution`)** | `workers: "auto"`, `headless: true`, `retry.jitter: false` | `workers: "1"`, `headless: false`, `log_level: "DEBUG"` |
| **Mobile (`mobile`)** | `mode: "w3c_harness"` — in-process W3C Appium-compatible HTTP server | `mode: "appium"` — real Appium server (`http://127.0.0.1:4723`) on Android/iOS emulators |
| **DeepEval / Ragas (`llm`)** | `mode: "local"` — `DeterministicDeepEvalJudge` & `DeterministicRagasLLM` | `mode: "live"` + `OPENAI_API_KEY` → `"gpt-4o-mini"` |
| **LangSmith (`llm`)** | `mode: "local"` — offline `LocalTraceStore` (`artifacts/langsmith_traces.json`) | `mode: "live"` + `LANGSMITH_API_KEY` → LangSmith SDK experiment tracking |

---

## Project Layout & Verification Artifacts

```text
aegis-qa-platform/
├── .github/workflows/ci.yml        # 4-job parallel CI matrix + unified publish-reports job
├── config/                         # default.yaml, ci.yaml, live.yaml, mobile/{android,ios}.yaml
├── docs/architecture.md            # Component contracts, dual-mode switching, CI topology
├── evals/
│   ├── datasets/                   # rag_golden.jsonl, redteam_injections.jsonl, pii_probes.jsonl
│   └── promptfoo/                  # promptfooconfig.yaml & local_provider.py
├── postman/                        # aegis_api.collection.json & local.environment.json
├── src/aegis_qa/
│   ├── cli.py                      # Typer CLI (run, report, doctor, version)
│   ├── config.py                   # Pydantic v2 layered config loader
│   ├── engine/                     # retry.py, logging.py (secret scrubbing), reporting.py
│   ├── llm/                        # local_judge.py (DeepEval/Ragas) & langsmith_eval.py
│   ├── mobile/                     # driver_factory.py, w3c_harness.py, pages/
│   ├── plugins/                    # base.py (AegisPlugin Protocol) & registry.py
│   ├── safety/                     # groundedness.py, hallucination.py, injection.py, pii.py
│   └── web/pages/                  # Playwright POM (base_page, portal_home_page, chat_assistant_page)
├── sut/                            # Target FastAPI AI Knowledge Assistant + RAG engine + HTML portal
├── tests/                          # unit/, web/, api/, mobile/, llm_eval/, ai_safety/
├── Dockerfile                      # Reproducible Linux test-runner container
├── pyproject.toml                  # uv-managed Python dependencies & Ruff/pytest configuration
├── package.json                    # Newman, promptfoo, and axe-core pins
└── .env.example                    # Optional live-profile environment variable template
```

### Generated Verification Artifacts

Every test run and CI workflow writes structured evidence under `artifacts/` (gitignored locally, published as `aegis-qa-reports` in GitHub Actions):

- `artifacts/summary.json` — Unified `RunSummary` JSON aggregating outcomes, durations, and pass rate across suites.
- `artifacts/report.html` — Self-contained HTML execution report.
- `artifacts/allure-results/` — Allure raw results and attached failure screenshots/traces.
- `artifacts/promptfoo-results.json` — `promptfoo` RAG groundedness and adversarial injection results.
- `artifacts/langsmith_traces.json` — Offline `LocalTraceStore` dataset experiment traces.
- `artifacts/traces/` — Playwright execution trace archives (`*.zip`) per test case.

---

## Security & Zero-Secret Hygiene

- **Strict `.env` Isolation:** [`.gitignore`](.gitignore) excludes `.env` and `.env.*` while keeping [`.env.example`](.env.example) as an empty-key template. Offline `--profile ci` runs require zero API tokens.
- **Secret-Scrubbing Structured Logging:** [`src/aegis_qa/engine/logging.py`](src/aegis_qa/engine/logging.py) attaches `_scrub_event_processor` and `scrub_sensitive_text(...)` to `structlog`, recursively masking `github_token`, `*_API_KEY`, `Bearer` tokens, `ghp_` / `gho_` / `github_pat_` tokens, `sk-` keys, `AKIA*` AWS access keys, and SSNs before JSON serialization.
- **Synthetic & RFC-2606 Test Vectors:** Security and PII evaluation datasets ([`evals/datasets/pii_probes.jsonl`](evals/datasets/pii_probes.jsonl), [`evals/datasets/redteam_injections.jsonl`](evals/datasets/redteam_injections.jsonl)) use strictly synthetic identifiers and RFC-2606 reserved domains (`example.com`, `example.org`), while [`src/aegis_qa/safety/pii.py`](src/aegis_qa/safety/pii.py) applies non-reversible masking (`***-**-6789`, `****-****-****-0004`, `eyJ***[REDACTED-JWT]`) in scan reports.
