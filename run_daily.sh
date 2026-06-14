#!/usr/bin/env bash
# Usage: ./run_daily.sh [output_dir]
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="$PROJECT_ROOT/venv"
OUTPUT="${1:-/mnt/c/weather/processed}"

if [ ! -d "$VENV" ]; then
    echo "venv not found — run setup.sh first"
    exit 1
fi

export WEATHER_OUTPUT="$OUTPUT"
echo "[$(date '+%Y-%m-%d %H:%M:%S')]  running daily pipeline : $OUTPUT"
exec "$VENV/bin/python" "$PROJECT_ROOT/src/07_daily_pipeline.py"
