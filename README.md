# Mirror (Reply Challenge v2)

Mirror is an agent-based fraud investigation pipeline for Reply Mirror scenarios.

## End-to-end flow
1. **Ingest** zip archives *or already-unzipped scenario folders* into raw + normalized + sqlite stores.
2. **Transcribe audio** (`audio/*.mp3`) with checksum caching.
3. **Enrich** all corpora with extracted metadata/entities + identity links.
4. **Build indexes** (Chroma per source type, including audio).
5. **Investigate** each transaction with a LangGraph agent workflow.
6. **Export submission** fraud transaction IDs with threshold policy.

## Core capabilities
- Parallel execution across scenarios/files/transactions with configurable worker pools (`--workers`, `MAX_WORKERS`).
- Hybrid retrieval: exact SQL/parquet + semantic Chroma.
- LangGraph orchestration with specialized nodes:
  - TransactionProfilerAgent
  - TransactionsRetrieverAgent
  - UsersRetrieverAgent
  - LocationsRetrieverAgent
  - SMSRetrieverAgent
  - MailsRetrieverAgent
  - AudioRetrieverAgent
  - EvidenceSynthesisAgent
  - FraudJudgeAgent (strong model)
- Deterministic risk features + LLM synthesis/judging.
- Langfuse-compatible node tracing (graceful no-op if unavailable).

## CLI
```bash
python -m mirror ingest --data-path <dir> --workdir <dir> [--workers N]
python -m mirror transcribe-audio --workdir <dir> [--scenario <scenario_slug>] [--workers N]
python -m mirror enrich --workdir <dir> [--scenario <scenario_slug>] [--workers N]
python -m mirror rebuild-indexes --workdir <dir> [--scenario <scenario_slug>] [--workers N]
python -m mirror investigate --workdir <dir> --scenario <scenario_slug> [--limit N] [--workers N]
python -m mirror predict --workdir <dir> --scenario <scenario_slug> [--calibrate-quantile 0.9]
python -m mirror export-submission --workdir <dir> --scenario <scenario_slug> --threshold 0.55 --output ./submission.txt
```

## Investigation artifacts
- `artifacts/investigations/<scenario>/<transaction_id>.json`
- `artifacts/investigations/<scenario>/<transaction_id>.md`
- `artifacts/predictions/<scenario>/predictions.csv`
- `artifacts/predictions/<scenario>/predictions.jsonl`

## Config
Copy `.env.example` -> `.env`.
Required keys: `OPENROUTER_API_KEY`, `MODEL_FAST`, `MODEL_STRONG`, `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_HOST`.

Useful optional settings:
- `DEFAULT_RISK_THRESHOLD`
- `UNLABELED_CALIBRATION_QUANTILE`
- `WHISPER_MODEL`, `WHISPER_DEVICE`, `WHISPER_COMPUTE_TYPE`
- `EMBEDDING_MODEL`

## Smoke sequence
```bash
python -m mirror ingest --data-path ./train_archives --workdir ./work
python -m mirror transcribe-audio --workdir ./work
python -m mirror enrich --workdir ./work
python -m mirror rebuild-indexes --workdir ./work --scenario deus_ex_train
python -m mirror investigate --workdir ./work --scenario deus_ex_train --limit 10
python -m mirror export-submission --workdir ./work --scenario deus_ex_train --threshold 0.6 --output ./deus_ex_submission.txt
```

## Known limitations
- LLM calls degrade to deterministic fallback if OpenRouter or model config is unavailable.
- Geographic checks currently rely on city-level consistency (not full geodesic routing).
- No supervised training step is required, but labeled evaluation hooks can be added later.
