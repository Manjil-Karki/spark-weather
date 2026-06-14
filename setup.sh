#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="$PROJECT_ROOT/venv"
DATA_RAW="$PROJECT_ROOT/data/raw"
CSV="$DATA_RAW/GlobalWeatherRepository.csv"
OUTPUT_WIN="/mnt/c/weather/processed"

echo "=== Weather Pipeline Setup ==="

if ! command -v java &>/dev/null; then
    echo "Java not found. Install with: sudo apt install -y default-jdk"
    exit 1
fi
echo "Java: $(java -version 2>&1 | head -1)"

if [ ! -d "$VENV" ]; then
    python3 -m venv "$VENV"
fi
echo "venv: $VENV"

"$VENV/bin/pip" install --quiet --upgrade pip
"$VENV/bin/pip" install --quiet -r "$PROJECT_ROOT/requirements.txt"
echo "packages installed"

# Kaggle CLI needs both "username" and "key" in kaggle.json; a raw token string is not enough
if [ ! -f "$HOME/.kaggle/kaggle.json" ]; then
    if [ -f "$HOME/.kaggle/access_token" ]; then
        TOKEN="$(tr -d '[:space:]' < "$HOME/.kaggle/access_token")"
        echo "{\"key\":\"$TOKEN\"}" > "$HOME/.kaggle/kaggle.json"
        chmod 600 "$HOME/.kaggle/kaggle.json"
        echo "converted access_token : kaggle.json"
    else
        echo "Kaggle credentials not found."
        echo "Add your token: mkdir -p ~/.kaggle && echo 'KGAT_yourtoken' > ~/.kaggle/access_token"
        exit 1
    fi
fi
chmod 600 "$HOME/.kaggle/kaggle.json"

HAS_USERNAME="$("$VENV/bin/python3" -c "import json; d=json.load(open('$HOME/.kaggle/kaggle.json')); print(d.get('username',''))" 2>/dev/null || echo '')"
if [ -z "$HAS_USERNAME" ]; then
    printf "Kaggle username (shown in kaggle.com/<username>): "
    read -r KAGGLE_USERNAME
    [ -z "$KAGGLE_USERNAME" ] && echo "No username entered." && exit 1
    "$VENV/bin/python3" - <<PYEOF
import json, pathlib
p = pathlib.Path("$HOME/.kaggle/kaggle.json")
d = json.loads(p.read_text())
d["username"] = "$KAGGLE_USERNAME"
p.write_text(json.dumps(d))
PYEOF
fi
echo "Kaggle credentials ready"

mkdir -p "$DATA_RAW"
if [ ! -f "$CSV" ]; then
    echo "Downloading dataset..."
    "$VENV/bin/kaggle" datasets download \
        -d nelgiriyewithana/global-weather-repository \
        -p "$DATA_RAW" --unzip
fi
echo "Dataset: $CSV"

if [ -d "/mnt/c" ]; then
    mkdir -p "$OUTPUT_WIN"
else
    OUTPUT_WIN="$PROJECT_ROOT/data/processed"
    mkdir -p "$OUTPUT_WIN"
    echo "Note: /mnt/c not found, using $OUTPUT_WIN"
fi

echo ""
echo "Running pipeline (01 : 06)..."
for script in 01_explore 02_preprocess 03_regression 04_clustering 05_classification 06_export; do
    echo "  $script.py"
    WEATHER_OUTPUT="$OUTPUT_WIN" "$VENV/bin/python" "$PROJECT_ROOT/src/${script}.py"
done

CRON_CMD="0 6 * * * cd $PROJECT_ROOT && WEATHER_OUTPUT=$OUTPUT_WIN $VENV/bin/python src/07_daily_pipeline.py >> /tmp/weather_cron.log 2>&1"
if crontab -l 2>/dev/null | grep -qF "07_daily_pipeline"; then
    echo "Cron job already registered"
else
    (crontab -l 2>/dev/null; echo "$CRON_CMD") | crontab -
    echo "Cron job registered (daily 06:00)"
fi

echo ""
echo "=== Done ==="
echo "Output: $OUTPUT_WIN"
echo "Logs:   /tmp/weather_pipeline.log"
echo "Tableau: Data > Connect > Text File > C:\\weather\\processed\\"
