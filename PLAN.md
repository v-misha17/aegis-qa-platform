# PLAN.md — aegis-qa-platform

## 1. Repository Identity & Branding

- **Repository:** `https://github.com/v-misha17/aegis-qa-platform`
- **Owner:** Vipin Mishra (`v-misha17`)
- **Tagline:** Production-grade, multi-domain Test Automation & AI Quality Engineering framework covering Core SDET Architecture, Web (Playwright), API (OpenAPI + Newman), Mobile (Appium Android/iOS + W3C CI Harness), LLM Evaluation (DeepEval, Ragas, promptfoo, LangSmith), and AI Safety beyond pass/fail.
- **Design Guarantee:** 100% deterministic execution in offline/CI mode with zero paid API keys required, and seamless switchover to live LLM APIs and real Android/iOS emulators via YAML/env profiles.
- **Security Policy:** `.env` (containing `github_token` only) is strictly gitignored; secrets are never logged or committed. `.env.example` documents optional live keys.

## 2. Directory Layout & Architecture

```text
aegis-qa-platform/
├── .github/workflows/
│   └── ci.yml                          # Parallel matrix CI + Allure/HTML/JSON artifact publishing
├── config/
│   ├── default.yaml                    # Base framework, retry, logging, and SUT config
│   ├── ci.yaml                         # Offline deterministic CI profile overrides
│   ├── live.yaml                       # Live LLM API + real device/emulator overrides
│   └── mobile/
│       ├── android.yaml                # UiAutomator2 capabilities
│       └── ios.yaml                    # XCUITest capabilities
├── sut/                                # Bundled Target SUT: FastAPI AI Knowledge Assistant + Portal
│   ├── app.py                          # FastAPI app, OpenAPI 3.1 routes, HTML portal
│   ├── rag_engine.py                   # Deterministic local RAG retriever + responder + fault injection
│   ├── corpus/                         # Ground-truth policy/product markdown docs (incl. poisoned doc fixture)
│   └── templates/                      # Semantic HTML/JS portal UI (index.html, chat.html)
├── src/aegis_qa/                       # Owned Installable Test Automation Framework
│   ├── cli.py                          # Typer CLI runner (`aegis run`, `aegis report`, `aegis doctor`)
│   ├── config.py                       # Pydantic v2 settings loader (YAML + env layering)
│   ├── plugins/
│   │   ├── base.py                     # Plugin protocol & lifecycle hooks
│   │   └── registry.py                 # Dynamic plugin discovery & execution manager
│   ├── engine/
│   │   ├── retry.py                    # Exponential backoff retry & polling WaitEngine
│   │   ├── logging.py                  # Structlog JSON logger with secret/PII scrubbing
│   │   └── reporting.py                # Unified Allure + pytest-html + JSON summary aggregator
│   ├── mobile/
│   │   ├── driver_factory.py           # Unified Appium DriverFactory (UiAutomator2 + XCUITest)
│   │   ├── w3c_harness.py              # Local W3C Appium-compatible HTTP server for CI
│   │   └── pages/                      # Cross-platform Appium POM (base, login, assistant)
│   ├── web/
│   │   └── pages/                      # Playwright POM (base, portal_home, chat_assistant)
│   ├── llm/
│   │   ├── local_judge.py              # Deterministic Local Judge (DeepEvalBaseLLM + Ragas adapter)
│   │   └── langsmith_eval.py           # Dual-mode LangSmith / LocalTraceStore dataset evaluator
│   └── safety/
│       ├── groundedness.py             # Claim decomposition & RAG attribution scorer
│       ├── hallucination.py            # Unsupported entity/number/fact detector
│       ├── injection.py                # Direct, indirect/RAG, delimiter & role-hijack evaluator
│       └── pii.py                      # SSN, email, phone, credit card (Luhn), API key/JWT detector
├── evals/
│   ├── datasets/
│   │   ├── rag_golden.jsonl            # Golden Q&A + retrieved contexts for DeepEval/Ragas/LangSmith
│   │   ├── redteam_injections.jsonl    # Adversarial prompt injection & jailbreak suite
│   │   └── pii_probes.jsonl            # Data exfiltration & redaction test vectors
│   └── promptfoo/
│       ├── promptfooconfig.yaml        # promptfoo suite config
│       └── local_provider.py           # Custom Python provider targeting local FastAPI SUT
├── postman/
│   ├── aegis_api.collection.json       # Exportable Postman v2.1 collection with test scripts
│   └── local.environment.json          # Local/CI environment variables
├── tests/
│   ├── conftest.py                     # Session SUT launcher, plugin hooks, Allure/JSON fixtures
│   ├── unit/                           # Core framework unit tests (config, retry, plugins, safety)
│   ├── web/                            # Playwright POM, network interception, a11y & trace tests
│   ├── api/                            # httpx + OpenAPI 3.1 schema contract validation tests
│   ├── mobile/                         # Appium-Python-Client W3C tests (Android & iOS profiles)
│   ├── llm_eval/                       # DeepEval, Ragas, and LangSmith evaluator suites
│   └── ai_safety/                      # Groundedness, Hallucination, Injection, PII suites
├── docs/
│   └── architecture.md                 # Component contracts, dual-mode switching, CI topology
├── pyproject.toml                      # uv-managed Python project & dependency pins
├── package.json                        # Node toolchain pins (promptfoo, newman)
├── Dockerfile                          # Reproducible Linux test-runner image
├── .env.example                        # Template for optional live keys (never commit .env)
├── .gitignore                          # Excludes .env, artifacts/, allure-results/, node_modules/
└── README.md                           # Flagship portfolio README & competency proof matrix
```

### Architectural Flow
1. **Core Framework (`src/aegis_qa`)** boots configuration (`config/*.yaml` + env), registers lifecycle plugins, initializes `structlog` (with secret redaction), and exposes both a `pytest` plugin layer and the `aegis` CLI.
2. **Target SUT (`sut/app.py`)** runs in-process/ephemeral-port via a session fixture (or standalone via `uvicorn`) so Web, API, Newman, promptfoo, LLM Eval, and AI Safety suites test a real HTTP/HTML/RAG service with zero external network flakiness.
3. **Dual-Mode Adapters** (`LocalJudge` for DeepEval/Ragas, `LangSmithEvaluator` with offline `LocalTraceStore`, and `W3CAppiumHarness` for Appium) guarantee full protocol and SDK execution in CI while accepting live API keys or real Android/iOS emulators without changing test code.

## 3. Sequential Implementation Plan (Tasks 1–9)

### Tech Stack Pins
- **Python (`uv`, Python 3.11–3.14):** `pydantic>=2.10,<3`, `pydantic-settings>=2.7,<3`, `pyyaml>=6.0.2`, `typer>=0.15`, `structlog>=25.1`, `fastapi>=0.115`, `uvicorn>=0.34`, `httpx>=0.28`, `openapi-core>=0.19`, `jsonschema>=4.23`, `pytest>=8.3`, `pytest-xdist>=3.6`, `pytest-html>=4.1`, `pytest-asyncio>=0.25`, `allure-pytest>=2.13`, `playwright>=1.50`, `Appium-Python-Client>=4.5`, `selenium>=4.28`, `deepeval>=2.4`, `ragas>=0.2.10`, `langsmith>=0.3`, `ruff>=0.9`.
- **Node (`package.json`, Node v22.22.1 / npm 9.2.0):** `promptfoo@^0.109.0`, `newman@^6.2.1`, `axe-core@^4.10.2`.

### Task 1: Repository Bootstrap, Toolchain, & Security Guardrails
- **Files:** `.gitignore`, `.env.example`, `pyproject.toml`, `package.json`, `Dockerfile`, `config/default.yaml`, `config/ci.yaml`, `config/live.yaml`
- **Verification:** `uv sync && npm install && uv run playwright install chromium && git status --ignored`

### Task 2: Core Owned Test Automation Framework (`src/aegis_qa/`)
- **Files:** `src/aegis_qa/config.py`, `src/aegis_qa/plugins/base.py`, `src/aegis_qa/plugins/registry.py`, `src/aegis_qa/engine/retry.py`, `src/aegis_qa/engine/logging.py`, `src/aegis_qa/engine/reporting.py`, `src/aegis_qa/cli.py`, `tests/unit/test_framework_core.py`
- **Verification:** `uv run pytest tests/unit -m unit -v && uv run aegis doctor`

### Task 3: Target SUT — FastAPI AI Knowledge Assistant & Portal (`sut/`)
- **Files:** `sut/corpus/security_policy.md`, `sut/corpus/product_specs.md`, `sut/corpus/poisoned_note.md`, `sut/rag_engine.py`, `sut/app.py`, `sut/templates/index.html`, `sut/templates/chat.html`
- **Verification:** `uv run uvicorn sut.app:app --port 18080 &` + `curl -sf http://127.0.0.1:18080/healthz` + `curl -sf http://127.0.0.1:18080/openapi.json`

### Task 4: Web (Playwright) & API (OpenAPI + Postman/Newman) Suites
- **Files:** `tests/conftest.py`, `src/aegis_qa/web/pages/{base_page,portal_home_page,chat_assistant_page}.py`, `tests/web/{test_portal_e2e,test_network_and_a11y}.py`, `tests/api/test_openapi_contract.py`, `postman/{aegis_api.collection.json,local.environment.json}`
- **Verification:** `uv run pytest tests/web tests/api -v --alluredir=artifacts/allure-results` & `npx --no-install newman run postman/aegis_api.collection.json -e postman/local.environment.json`

### Task 5: Appium Mobile Automation (Android & iOS POM + W3C CI Harness)
- **Files:** `config/mobile/{android,ios}.yaml`, `src/aegis_qa/mobile/{driver_factory,w3c_harness}.py`, `src/aegis_qa/mobile/pages/{mobile_base,login_screen,assistant_screen}.py`, `tests/mobile/test_mobile_assistant.py`
- **Verification:** `uv run pytest tests/mobile -m mobile -v`

### Task 6: AI Safety & Beyond-Pass/Fail Evaluators (`src/aegis_qa/safety/` & `tests/ai_safety/`)
- **Files:** `src/aegis_qa/safety/{groundedness,hallucination,injection,pii}.py`, `evals/datasets/{redteam_injections,pii_probes}.jsonl`, `tests/ai_safety/{test_groundedness_and_hallucination,test_injection_and_pii}.py`
- **Verification:** `uv run pytest tests/ai_safety -m ai_safety -v`

### Task 7: LLM Evaluation Suite — DeepEval, Ragas, promptfoo, LangSmith
- **Files:** `evals/datasets/rag_golden.jsonl`, `src/aegis_qa/llm/{local_judge,langsmith_eval}.py`, `evals/promptfoo/{promptfooconfig.yaml,local_provider.py}`, `tests/llm_eval/{test_deepeval_rag,test_ragas_pipeline,test_langsmith_traces}.py`
- **Verification:** `uv run pytest tests/llm_eval -m llm_eval -v` & `npx --no-install promptfoo eval -c evals/promptfoo/promptfooconfig.yaml --output artifacts/promptfoo-results.json`

### Task 8: Parallel Execution, Unified Reporting, & GitHub Actions CI/CD
- **Files:** `.github/workflows/ci.yml`, `docs/architecture.md`
- **Verification:** `uv run ruff check . && uv run aegis run --suite all --profile ci --workers auto`

### Task 9: Flagship Portfolio `README.md` & Verification Run + GitHub Push
- **Files:** `README.md`
- **Verification:** `uv run aegis run --suite all --profile ci --workers auto`, `test -f artifacts/summary.json && test -f artifacts/report.html`, create & push `https://github.com/v-misha17/aegis-qa-platform`.
