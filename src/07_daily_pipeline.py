"""Daily export runner. Refreshes Tableau CSVs without retraining models."""
import sys
import subprocess
import logging
from datetime import date, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import PIPELINE_EXPIRY, PROJECT_ROOT

LOG_FILE = Path("/tmp/weather_pipeline.log")
logging.basicConfig(
    filename=str(LOG_FILE),
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)


def log(msg):
    logging.info(msg)
    print(msg)


if date.today() > PIPELINE_EXPIRY:
    log(f"Pipeline expired ({PIPELINE_EXPIRY}) — remove this cron job with: crontab -e")
    sys.exit(0)

SRC   = PROJECT_ROOT / "src"
STEPS = [SRC / "06_export.py"]

log(f"Pipeline started {datetime.now():%Y-%m-%d %H:%M}")
start = datetime.now()

for script in STEPS:
    log(f"running {script.name}")
    result = subprocess.run([sys.executable, str(script)], capture_output=True, text=True)
    if result.stdout.strip():
        logging.info(result.stdout.strip())
    if result.returncode != 0:
        log(f"FAILED {script.name}")
        logging.error(result.stderr.strip())
        sys.exit(1)
    log(f"done    {script.name}")

log(f"Pipeline complete in {(datetime.now() - start).seconds}s")
