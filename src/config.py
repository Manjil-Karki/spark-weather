import os
import sys
from pathlib import Path
from datetime import date

PROJECT_ROOT  = Path(__file__).resolve().parent.parent
RAW_DIR       = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

# Set WEATHER_OUTPUT to /mnt/c/weather/processed for Tableau on Windows
OUTPUT_DIR = Path(os.environ.get("WEATHER_OUTPUT", str(PROCESSED_DIR)))

RAW_CSV     = RAW_DIR / "GlobalWeatherRepository.csv"
CLEANED_CSV = OUTPUT_DIR / "cleaned_weather.csv"

PIPELINE_EXPIRY = date(2026, 9, 1)

RANDOM_SEED      = 42
TRAIN_RATIO      = 0.8
TOP_N_CONDITIONS = 8
KMEANS_K_RANGE   = range(2, 9)

GBT_MAX_ITER  = 100
GBT_MAX_DEPTH = 8

RF_NUM_TREES  = 200
RF_MAX_DEPTH  = 12

REGRESSION_FEATURES = [
    "latitude",
    "longitude",
    # sin/cos wraps Dec–Jan adjacency that raw month integers break
    "sin_month",
    "cos_month",
    # latitude × seasonal position — temperature depends on both, not either alone
    "lat_x_sin_month",
    "lat_x_cos_month",
    "humidity",
    "pressure_mb",
    "uv_index",
    "cloud",
    "wind_kph",
    "precip_mm",
    "visibility_km",
    "is_day",
    "air_quality_co",
    "air_quality_ozone",
    "air_quality_pm25",
    "air_quality_pm10",
]

CLUSTERING_FEATURES = [
    "temperature_celsius",
    "precip_mm",
    "humidity",
    "uv_index",
    "wind_kph",
]

# Excludes lat/month: sky condition depends on today's atmosphere, not geography
CLASSIFICATION_FEATURES = [
    "temperature_celsius",
    "feelslike_celsius",
    "dew_point_celsius",
    "humidity",
    "pressure_mb",
    "uv_index",
    "cloud",
    "wind_kph",
    "precip_mm",
    "precip_bin",
    "visibility_km",
    "is_day",
    "sin_hour",
    "cos_hour",
    "sin_wind",
    "cos_wind",
    "air_quality_co",
    "air_quality_ozone",
    "air_quality_pm25",
    "air_quality_pm10",
]

SPARK_APP_NAME           = "GlobalWeatherAnalytics"
SPARK_DRIVER_MEMORY      = "5g"
SPARK_SHUFFLE_PARTITIONS = "8"


def get_spark(app_name: str = SPARK_APP_NAME):
    from pyspark.sql import SparkSession
    return (
        SparkSession.builder
        .appName(app_name)
        .config("spark.driver.memory", SPARK_DRIVER_MEMORY)
        .config("spark.sql.shuffle.partitions", SPARK_SHUFFLE_PARTITIONS)
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )
