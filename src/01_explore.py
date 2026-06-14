"""Exploratory summary of the raw dataset. Run once; take screenshots for Appendix B."""
import sys
import socket
import getpass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import get_spark, RAW_CSV
from pyspark.sql import functions as F

print(f"Host: {socket.gethostname()}  User: {getpass.getuser()}  Python: {sys.version.split()[0]}")

spark = get_spark("WeatherExplore")
spark.sparkContext.setLogLevel("WARN")
print(f"Spark {spark.version}\n")

df = spark.read.csv(str(RAW_CSV), header=True, inferSchema=True)
print(f"Rows: {df.count():,}   Columns: {len(df.columns)}\n")

rename_map = {
    "air_quality_Carbon_Monoxide":  "air_quality_co",
    "air_quality_Ozone":            "air_quality_ozone",
    "air_quality_Nitrogen_dioxide": "air_quality_no2",
    "air_quality_Sulphur_dioxide":  "air_quality_so2",
    "air_quality_PM2.5":            "air_quality_pm25",
    "air_quality_PM10":             "air_quality_pm10",
    "air_quality_us-epa-index":     "air_quality_us_epa_index",
    "air_quality_gb-defra-index":   "air_quality_gb_defra_index",
}
for old, new in rename_map.items():
    if old in df.columns:
        df = df.withColumnRenamed(old, new)

print("Schema:")
df.printSchema()

print("Summary statistics:")
df.describe().show(truncate=False)

print("Null counts per column:")
df.select([
    F.sum(F.when(F.col(c).isNull() | (F.col(c).cast("string") == ""), 1).otherwise(0)).alias(c)
    for c in df.columns
]).show(vertical=True, truncate=False)

print("Date range:")
df.selectExpr("min(last_updated) as earliest", "max(last_updated) as latest").show(truncate=False)

print("Top 15 weather conditions:")
df.groupBy("condition_text").count().orderBy("count", ascending=False).show(15, truncate=False)

print("Records per country (top 20):")
df.groupBy("country").count().orderBy("count", ascending=False).show(20, truncate=False)

print("Temperature distribution:")
df.select("temperature_celsius").summary("min", "25%", "50%", "75%", "max").show()

aq_cols = [c for c in df.columns if c.startswith("air_quality")]
if aq_cols:
    print("Air quality columns:")
    df.select(aq_cols).describe().show(truncate=False)

spark.stop()
