# Compliance Agent

This repository implements a LangGraph-based healthcare compliance checker. It retrieves clauses from `sample_policy.pdf`, asks a Groq model to produce a verdict, has a critic review the evidence, and applies input/output guardrails.

## Prerequisites

- Python 3.10 or newer
- A Groq API key

Create and activate a virtual environment, install the dependencies, and configure the key:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt

cp .env.example .env
# Edit .env and set GROQ_API_KEY=...
```

## Build the policy index

The checker reads a persistent Chroma index named `policy`. Rebuild it whenever `sample_policy.pdf` changes:

```bash
python3 ingest.py
```

This recreates `chroma_db/` with clauses parsed from `sample_policy.pdf`.

## Run a compliance check

Use the guarded entry point for a simple JSON result:

```bash
python3 step8_guarded.py "A clinic submitted an MRI claim with no prior authorization. Is the claim compliant?"
```

To generate a timestamped Markdown and JSON audit trail under `reports/`, run:

```bash
python3 step9_report.py "A CT scan was performed in the ER with no prior authorization. Is it compliant?"
```

Each command prints the result and the report command also prints the paths it writes.

## Run the evaluation cases

```bash
python3 eval_runner.py
```

The runner loads `eval_cases.json`, applies a 3-second delay between calls to reduce free-tier rate-limit pressure, and writes `eval_results_<timestamp>.json` in the repository root.
