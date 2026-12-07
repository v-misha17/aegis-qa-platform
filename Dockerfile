FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    PROMPTFOO_PYTHON=/app/.venv/bin/python \
    PROMPTFOO_DISABLE_TELEMETRY=1 \
    PROMPTFOO_DISABLE_UPDATE=1 \
    NO_PROXY=127.0.0.1,localhost \
    PATH="/app/.venv/bin:/root/.local/bin:${PATH}"

WORKDIR /app

# Install system dependencies, Node.js 22, and uv
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    git \
    gnupg \
    && mkdir -p /etc/apt/keyrings \
    && curl -fsSL https://deb.nodesource.com/gpgkey/nodesource-repo.gpg.gpg | gpg --dearmor -o /etc/apt/keyrings/nodesource.gpg \
    && echo "deb [signed-by=/etc/apt/keyrings/nodesource.gpg] https://deb.nodesource.com/node_22.x nodistro main" > /etc/apt/sources.list.d/nodesource.list \
    && apt-get update \
    && apt-get install -y --no-install-recommends nodejs \
    && curl -LsSf https://astral.sh/uv/install.sh | sh \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies with uv
COPY pyproject.toml uv.lock .python-version ./
COPY src/ ./src/
RUN uv sync --frozen

# Install Node dependencies (promptfoo, newman, axe-core)
COPY package.json package-lock.json ./
RUN npm ci

# Install Chromium and its Linux dependencies for Playwright
RUN uv run playwright install --with-deps chromium

# Copy remaining project files
COPY config/ ./config/
COPY sut/ ./sut/
COPY evals/ ./evals/
COPY postman/ ./postman/
COPY tests/ ./tests/

CMD ["uv", "run", "aegis", "run", "--suite", "all", "--profile", "ci", "--workers", "auto"]
