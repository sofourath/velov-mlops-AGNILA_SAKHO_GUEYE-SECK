#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
set -a
. ./.env
set +a

docker compose -f compose.yaml -f compose.mlflow.yaml -f compose.vm.yaml \
  --profile tools run --rm --no-deps replay \
  python -m velov.monitor \
  --db "postgresql://velov:${POSTGRES_PASSWORD}@db:5432/velov" \
  --data /app/data/velov_history.csv \
  --out /app/reports/
