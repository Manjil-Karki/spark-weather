"""Clean raw CSV and engineer features; writes cleaned_weather.csv to OUTPUT_DIR."""
import sys
import math
import socket
import getpass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import get_spark, RAW_CSV, OUTPUT_DIR, CLEANED_CSV
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType, IntegerType

print(f"Host: {socket.gethostname()}  User: {getpass.getuser()}")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
spark = get_spark("WeatherPreprocess")
spark.sparkContext.setLogLevel("WARN")

df = spark.read.csv(str(RAW_CSV), header=True, inferSchema=True)
print(f"Raw: {df.count():,} rows, {len(df.columns)} columns")

# Drop duplicates on (location, timestamp) before any cleaning so medians aren't skewed
n_before = df.count()
df = df.dropDuplicates(["location_name", "last_updated"])
print(f"Duplicates removed: {n_before - df.count()}")

# Column names with dots/dashes break VectorAssembler and col() selectors
rename_map = {
    "air_quality_Carbon_Monoxide":  "air_quality_co",
    "air_quality_Ozone":            "air_quality_ozone",
    "air_quality_Nitrogen_dioxide": "air_quality_no2",
    "air_quality_Sulphur_dioxide":  "air_quality_so2",
    "air_quality_PM2.5":            "air_quality_pm25",
    "air_quality_PM10":             "air_quality_pm10",
    "air_quality_us-epa-index":     "air_quality_us_epa_index",
    "air_quality_gb-defra-index":   "air_quality_gb_defra_index",
    "feels_like_celsius":           "feelslike_celsius",
    "feels_like_fahrenheit":        "feelslike_fahrenheit",
}
for old, new in rename_map.items():
    if old in df.columns:
        df = df.withColumnRenamed(old, new)

double_cols = [
    "temperature_celsius", "temperature_fahrenheit",
    "feelslike_celsius", "feelslike_fahrenheit",
    "windchill_celsius", "windchill_fahrenheit",
    "heatindex_celsius", "heatindex_fahrenheit",
    "dewpoint_celsius", "dewpoint_fahrenheit",
    "wind_mph", "wind_kph", "gust_kph", "gust_mph",
    "pressure_mb", "pressure_in",
    "precip_mm", "precip_in",
    "visibility_km", "visibility_miles",
    "uv_index", "latitude", "longitude",
    "air_quality_co", "air_quality_ozone",
    "air_quality_no2", "air_quality_so2",
    "air_quality_pm25", "air_quality_pm10",
]
int_cols = [
    "humidity", "cloud", "wind_degree",
    "moon_illumination", "is_day",
    "air_quality_us_epa_index", "air_quality_gb_defra_index",
]

for c in double_cols:
    if c in df.columns:
        df = df.withColumn(c, F.col(c).cast(DoubleType()))
for c in int_cols:
    if c in df.columns:
        df = df.withColumn(c, F.col(c).cast(IntegerType()))

df = df.withColumn("last_updated", F.coalesce(
    F.to_timestamp("last_updated", "yyyy-MM-dd HH:mm"),
    F.to_timestamp("last_updated", "yyyy-MM-dd H:mm"),
    F.to_timestamp("last_updated"),
))

for c in [c for c, t in df.dtypes if t == "string"]:
    df = df.withColumn(c, F.trim(F.col(c)))

# Air quality columns use -9999 as a missing-data sentinel instead of null
sentinel_cols = ["air_quality_co", "air_quality_so2",
                 "air_quality_pm25", "air_quality_pm10",
                 "air_quality_no2", "air_quality_ozone"]
total_replaced = 0
for c in sentinel_cols:
    if c in df.columns:
        n = df.filter(F.col(c) < 0).count()
        if n > 0:
            df = df.withColumn(c, F.when(F.col(c) < 0, None).otherwise(F.col(c)))
            total_replaced += n
print(f"Sentinel values replaced: {total_replaced}")

outlier_caps = {
    "wind_kph":    (0,   400.0),
    "wind_mph":    (0,   250.0),
    "gust_kph":    (0,   400.0),
    "gust_mph":    (0,   250.0),
    "pressure_mb": (870, 1085.0),
}
for c, (lo, hi) in outlier_caps.items():
    if c in df.columns:
        n = df.filter((F.col(c) < lo) | (F.col(c) > hi)).count()
        if n > 0:
            df = df.withColumn(c, F.when((F.col(c) < lo) | (F.col(c) > hi), None).otherwise(F.col(c)))
            print(f"  {c}: nulled {n} out-of-range values")

if "temperature_celsius" in df.columns:
    n = df.filter((F.col("temperature_celsius") > 60) | (F.col("temperature_celsius") < -90)).count()
    if n > 0:
        df = df.withColumn("temperature_celsius", F.when(
            (F.col("temperature_celsius") > 60) | (F.col("temperature_celsius") < -90), None
        ).otherwise(F.col("temperature_celsius")))
        print(f"  temperature_celsius: nulled {n} impossible values")

# "Partly cloudy" and "Partly Cloudy" are the same condition
df = df.withColumn("condition_text", F.initcap(F.col("condition_text")))

before = df.count()
df = df.filter(F.col("temperature_celsius").isNotNull())
print(f"Rows dropped (null temperature): {before - df.count()}")


def null_summary(df, label):
    counts = df.select([
        F.sum(F.col(c).isNull().cast("int")).alias(c) for c in df.columns
    ]).collect()[0].asDict()
    non_zero = {k: v for k, v in counts.items() if v > 0}
    print(f"Null counts ({label}):")
    if non_zero:
        for col, n in sorted(non_zero.items(), key=lambda x: x[1], reverse=True):
            print(f"  {col:<40s}  {n:>7,}")
    else:
        print("  (none)")


null_summary(df, "before imputation")

# Median is robust to the right skew in air quality columns (max CO reaches 38,879)
impute_cols = [c for c in double_cols + int_cols if c in df.columns]
print("Imputing nulls with column median...")
for c in impute_cols:
    n = df.filter(F.col(c).isNull()).count()
    if n > 0:
        median = df.approxQuantile(c, [0.5], 0.01)[0]
        df = df.fillna({c: median})
        print(f"  {c}: filled {n} with median={median:.4f}")

null_summary(df, "after imputation")

df = (df
      .withColumn("year",        F.year("last_updated"))
      .withColumn("month",       F.month("last_updated"))
      .withColumn("day_of_week", F.dayofweek("last_updated")))

df = df.withColumn("season",
    F.when(F.col("month").isin(12, 1, 2), "Winter")
     .when(F.col("month").isin(3, 4, 5),  "Spring")
     .when(F.col("month").isin(6, 7, 8),  "Summer")
     .otherwise("Autumn"))

# Raw month treats Dec(12) and Jan(1) as 11 apart; sin/cos wraps the cycle
df = (df
      .withColumn("sin_month", F.sin(2 * math.pi * F.col("month") / 12))
      .withColumn("cos_month", F.cos(2 * math.pi * F.col("month") / 12)))

df = (df
      .withColumn("lat_x_sin_month", F.col("latitude") * F.col("sin_month"))
      .withColumn("lat_x_cos_month", F.col("latitude") * F.col("cos_month")))

df = df.withColumn("precip_bin", F.when(F.col("precip_mm") > 0, 1).otherwise(0))

df = df.withColumn("is_day", F.when(
    (F.hour("last_updated") >= 6) & (F.hour("last_updated") < 19), 1
).otherwise(0))

df = (df
      .withColumn("sin_hour", F.sin(2 * math.pi * F.hour("last_updated") / 24))
      .withColumn("cos_hour", F.cos(2 * math.pi * F.hour("last_updated") / 24)))

# Raw wind_degree treats 359° and 1° as 358 apart; sin/cos makes them adjacent
df = (df
      .withColumn("sin_wind", F.sin(2 * math.pi * F.col("wind_degree") / 360))
      .withColumn("cos_wind", F.cos(2 * math.pi * F.col("wind_degree") / 360)))

# Magnus approximation: direct condensation-risk signal for Mist/Fog classification
df = df.withColumn(
    "dew_point_celsius",
    F.col("temperature_celsius") - ((100 - F.col("humidity")) / 5.0)
)

keep = [
    "country", "location_name", "latitude", "longitude",
    "last_updated", "year", "month", "day_of_week", "season",
    "sin_month", "cos_month", "lat_x_sin_month", "lat_x_cos_month",
    "temperature_celsius", "feelslike_celsius", "dew_point_celsius",
    "humidity", "pressure_mb", "cloud", "visibility_km", "uv_index",
    "wind_kph", "wind_degree", "wind_direction",
    "precip_mm", "precip_bin", "is_day", "sin_hour", "cos_hour", "sin_wind", "cos_wind",
    "air_quality_co", "air_quality_ozone",
    "air_quality_no2", "air_quality_so2",
    "air_quality_pm25", "air_quality_pm10",
    "air_quality_us_epa_index",
    "condition_text", "moon_phase",
]
keep = [c for c in keep if c in df.columns]
df = df.select(keep)

print(f"\nCleaned: {df.count():,} rows, {len(df.columns)} columns")
df.show(5, truncate=True)

df.toPandas().to_csv(str(CLEANED_CSV), index=False, encoding="utf-8-sig", na_rep="")
print(f"Saved : {CLEANED_CSV}")

spark.stop()
