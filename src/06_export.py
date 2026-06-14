"""Build Tableau-ready CSVs from cleaned data and ML outputs. Appends one row to metrics log."""
import sys
import json
import socket
import getpass
from pathlib import Path
from datetime import date

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd
from config import get_spark, CLEANED_CSV, OUTPUT_DIR
from pyspark.sql import functions as F

print(f"Host: {socket.gethostname()}  User: {getpass.getuser()}")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
spark = get_spark("WeatherExport")
spark.sparkContext.setLogLevel("WARN")


def overwrite(spark_df, filename):
    spark_df.toPandas().to_csv(str(OUTPUT_DIR / filename), index=False, encoding="utf-8-sig", na_rep="")
    print(f"  wrote : {filename}")


df = spark.read.csv(str(CLEANED_CSV), header=True, inferSchema=True)
df = df.withColumn("date", F.to_date("last_updated"))
print(f"Loaded: {df.count():,} rows\n")

overwrite(df.groupBy("country").agg(
    F.avg("temperature_celsius").alias("avg_temp_c"),
    F.avg("humidity").alias("avg_humidity"),
    F.avg("precip_mm").alias("avg_precip_mm"),
    F.avg("uv_index").alias("avg_uv_index"),
    F.avg("air_quality_pm25").alias("avg_pm25"),
    F.avg("air_quality_pm10").alias("avg_pm10"),
    F.avg("air_quality_co").alias("avg_co"),
    F.avg("air_quality_ozone").alias("avg_ozone"),
    F.count("*").alias("record_count"),
), "world_map_agg.csv")

overwrite(df.groupBy("date", "country").agg(
    F.avg("temperature_celsius").alias("avg_temp_c"),
    F.avg("humidity").alias("avg_humidity"),
    F.avg("precip_mm").alias("avg_precip_mm"),
    F.avg("air_quality_pm25").alias("avg_pm25"),
    F.avg("wind_kph").alias("avg_wind_kph"),
).orderBy("date", "country"), "time_series_agg.csv")

aq_cols = [c for c in ["air_quality_pm25", "air_quality_pm10",
                        "air_quality_co", "air_quality_ozone",
                        "air_quality_no2"] if c in df.columns]
overwrite(df.groupBy("country", "season").agg(
    *[F.avg(c).alias(c.replace("air_quality_", "avg_")) for c in aq_cols]
), "heatmap_agg.csv")

corr_keep = [c for c in [
    "country", "temperature_celsius", "humidity", "pressure_mb",
    "uv_index", "wind_kph", "precip_mm", "visibility_km",
    "air_quality_pm25", "air_quality_pm10", "air_quality_co", "air_quality_ozone",
] if c in df.columns]
overwrite(df.select(corr_keep), "correlation_data.csv")

for fname in ["predictions_regression.csv", "predictions_classification.csv",
              "clustering_results.csv", "elbow_costs.csv"]:
    p = OUTPUT_DIR / fname
    print(f"  {'ok' if p.exists() else 'MISSING'} : {fname}")

spark.stop()

def load_metric(json_file, key):
    p = OUTPUT_DIR / json_file
    return json.loads(p.read_text()).get(key) if p.exists() else None

row = pd.DataFrame([{
    "date":       date.today().isoformat(),
    "rmse":       load_metric("metrics_regression.json",     "rmse"),
    "mae":        load_metric("metrics_regression.json",     "mae"),
    "r2":         load_metric("metrics_regression.json",     "r2"),
    "accuracy":   load_metric("metrics_classification.json", "accuracy"),
    "f1":         load_metric("metrics_classification.json", "f1"),
    "precision":  load_metric("metrics_classification.json", "precision"),
    "recall":     load_metric("metrics_classification.json", "recall"),
    "silhouette": load_metric("metrics_clustering.json",     "silhouette"),
    "optimal_k":  load_metric("metrics_clustering.json",     "optimal_k"),
}])

metrics_log = OUTPUT_DIR / "model_metrics_log.csv"
row.to_csv(str(metrics_log), mode="a" if metrics_log.exists() else "w",
           header=not metrics_log.exists(), index=False)
print(f"\nAppended : model_metrics_log.csv ({date.today()})")
