# Contributing to Compresr SDK

Thank you for your interest in contributing! This guide will help you get started.

## Development Setup

### Prerequisites
- Python>=3.9+
- Git

### Setup

```bash
# Clone the repository
git clone git@github.com:Compresr-ai/Compresr-SDK.git
cd Compresr-SDK

# Copy the environment template and add your API key
cp .env.example .env
```

## CI/CD Workflows

The repository has GitHub Actions workflows that run automatically on every push/PR:

1. **Python SDK** - Code style checks + tests
   - black (formatting)
   - isort (import sorting)
   - mypy (type checking)
   - ruff (linting)
   - Unit, integration, and performance tests

2. **curl SDK** - Shell script linting + tests
   - shellcheck (bash linting)
   - Test scripts validation

3. **Security** - Scans for hardcoded API keys

All workflows must pass before merging.

### GitHub Secrets Setup

Navigate to **Settings → Secrets and variables → Actions** and add:

- `COMPRESR_API_KEY` - Your Compresr API key for integration tests (optional, only needed for integration tests)

### Test Locally Before Pushing

`./test_ci_local.sh` runs the SDK checks directly on your machine (no Docker
or `act`). Run it from the repository root after setting up the Python and
TypeScript dev dependencies:

```bash
(cd python && pip install -e ".[dev,all]")
(cd typescript && npm ci)

./test_ci_local.sh           # integration tests target http://localhost:8000
./test_ci_local.sh --prod    # integration tests target https://api.compresr.ai
```

The script loads `.env` from the repository root if it exists, so put
`COMPRESR_API_KEY` there (see `.env.example`). It runs, in order:

1. Python linting (black, isort, mypy, ruff)
2. Python unit and integration tests
3. curl SDK tests
4. TypeScript linting and tests
5. A scan for hardcoded API keys

Integration and curl tests need a reachable API; without `--prod` they expect
a backend on `localhost:8000`, or set `COMPRESR_BASE_URL` to another endpoint.

## Questions?

- Open a [Discussion](https://github.com/Compresr-ai/Compresr-SDK/discussions)
- Email: support@compresr.ai
