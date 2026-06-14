# Global Weather Analytics

PySpark ML pipeline and Tableau dashboards for the Global Weather Repository dataset.
Covers temperature regression (GBT), climate clustering (K-Means), and weather condition
classification (Random Forest).

## Requirements

- Python 3.10+
- Java 8 or 11 (required by PySpark)
- Kaggle account with API token
- Tableau Desktop (to open `docs/proper_vizz.twb`)

On WSL/Ubuntu:
```
sudo apt update && sudo apt install -y default-jdk
```

## Setup

Add your Kaggle token first:
```
mkdir -p ~/.kaggle
echo 'KGAT_yourtoken' > ~/.kaggle/access_token
```

Then run setup once:
```
bash setup.sh
```

This will create the virtual environment, download the dataset, run the full pipeline
(explore : preprocess : regression : clustering : classification : export), and register
the daily cron job.

Output CSVs are written to `/mnt/c/weather/processed/` (Windows-accessible via WSL).
If `/mnt/c` is not available they go to `data/processed/` instead.

## Running the daily export manually

```
bash run_daily.sh
```

This reruns only the export step (`06_export.py`) to refresh Tableau data without
retraining the models. Pass a custom output path as the first argument if needed:
```
bash run_daily.sh /custom/path
```

## Cron job

`setup.sh` registers the job automatically. To check it:
```
crontab -l
```

It runs at 06:00 every day:
```
0 6 * * * cd /path/to/weather && WEATHER_OUTPUT=/mnt/c/weather/processed \
  venv/bin/python src/07_daily_pipeline.py >> /tmp/weather_cron.log 2>&1
```

To remove it:
```
crontab -e
```

Logs: `/tmp/weather_pipeline.log` and `/tmp/weather_cron.log`

## Tableau

Open `visualization/proper_vizz.twb` in Tableau Desktop. When prompted for data sources, point
them to the CSVs in `C:\weather\processed\` (or wherever your output directory is).
