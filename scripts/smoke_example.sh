#!/usr/bin/env bash
set -euo pipefail

python -m mirror ingest --data-path ./train_archives --workdir ./work
python -m mirror transcribe-audio --workdir ./work
python -m mirror enrich --workdir ./work
python -m mirror rebuild-indexes --workdir ./work --scenario deus_ex_train
python -m mirror investigate --workdir ./work --scenario deus_ex_train --limit 10
python -m mirror export-submission --workdir ./work --scenario deus_ex_train --threshold 0.6 --output ./deus_ex_submission.txt
