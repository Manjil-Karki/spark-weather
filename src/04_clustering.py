"""K-Means clustering: groups cities into climate zones, selects k by silhouette score."""
import sys
import json
import socket
import getpass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd
from config import (
    get_spark, CLEANED_CSV, OUTPUT_DIR,
    CLUSTERING_FEATURES, RANDOM_SEED, KMEANS_K_RANGE,
)

# temp_std (per-city temperature variability) separates stable tropical from seasonal continental
CITY_FEATURES = CLUSTERING_FEATURES + ["temp_std"]

from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator
from pyspark.sql import functions as F

print(f"Host: {socket.gethostname()}  User: {getpass.getuser()}")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
spark = get_spark("WeatherClustering")
spark.sparkContext.setLogLevel("WARN")

df = spark.read.csv(str(CLEANED_CSV), header=True, inferSchema=True)
df = df.dropna(subset=CLUSTERING_FEATURES)
print(f"Observation rows: {df.count():,}")

# Cluster on city-level means so each city gets one assignment, not one per observation
agg_exprs = [F.avg(c).alias(c) for c in CLUSTERING_FEATURES]
agg_exprs += [
    F.stddev("temperature_celsius").alias("temp_std"),
    F.avg("latitude").alias("latitude"),
    F.avg("longitude").alias("longitude"),
]
city_df = df.groupBy("country", "location_name").agg(*agg_exprs).dropna(subset=CITY_FEATURES)
n_cities = city_df.count()
print(f"City-level rows: {n_cities}  Features: {CITY_FEATURES}\n")

assembler = VectorAssembler(inputCols=CITY_FEATURES, outputCol="raw_features", handleInvalid="skip")
scaler    = StandardScaler(inputCol="raw_features", outputCol="features", withMean=True, withStd=True)

sil_evaluator = ClusteringEvaluator(featuresCol="features", predictionCol="prediction")
costs = []
print("k selection (silhouette + inertia):")
for k in KMEANS_K_RANGE:
    km     = KMeans(featuresCol="features", k=k, seed=RANDOM_SEED, maxIter=50)
    pipe   = Pipeline(stages=[assembler, scaler, km])
    fitted = pipe.fit(city_df)
    cost   = fitted.stages[-1].summary.trainingCost
    sil_k  = sil_evaluator.evaluate(fitted.transform(city_df))
    costs.append({"k": k, "cost": cost, "silhouette": sil_k})
    print(f"  k={k}  inertia={cost:>12,.2f}  silhouette={sil_k:.4f}")

pd.DataFrame(costs).to_csv(str(OUTPUT_DIR / "elbow_costs.csv"), index=False)

optimal_k = max(max(costs, key=lambda x: x["silhouette"])["k"], 2)
print(f"\nOptimal k: {optimal_k}")

km_final  = KMeans(featuresCol="features", k=optimal_k, seed=RANDOM_SEED, maxIter=100)
pipeline  = Pipeline(stages=[assembler, scaler, km_final])
km_model  = pipeline.fit(city_df)
city_clustered = km_model.transform(city_df).withColumnRenamed("prediction", "cluster_id")

evaluator  = ClusteringEvaluator(featuresCol="features", predictionCol="cluster_id")
silhouette = evaluator.evaluate(city_clustered)
inertia    = km_model.stages[-1].summary.trainingCost

from sklearn.metrics import davies_bouldin_score as _db_score
_pdf = city_clustered.select(*(CITY_FEATURES + ["cluster_id"])).toPandas()
davies_bouldin = _db_score(_pdf[CITY_FEATURES].values, _pdf["cluster_id"].values)

print(f"Silhouette: {silhouette:.4f}  Inertia: {inertia:,.2f}  Davies-Bouldin: {davies_bouldin:.4f}")

print("\nCluster profiles:")
profile_exprs = [F.avg(c).alias(f"avg_{c}") for c in CITY_FEATURES] + [F.count("*").alias("city_count")]
city_clustered.groupBy("cluster_id").agg(*profile_exprs).orderBy("cluster_id").show(truncate=False)

print("Sample cities per cluster:")
from pyspark.sql.window import Window
w = Window.partitionBy("cluster_id").orderBy("country")
(city_clustered
 .withColumn("rn", F.row_number().over(w))
 .filter(F.col("rn") <= 3)
 .select("cluster_id", "country", *CITY_FEATURES)
 .orderBy("cluster_id")
 .show(truncate=False))

df_labeled = df.join(
    city_clustered.select("country", "location_name", "cluster_id"),
    on=["country", "location_name"], how="left",
)

out_cols = (
    [c for c in ["country", "location_name", "latitude", "longitude"] if c in df_labeled.columns]
    + ["cluster_id"] + CLUSTERING_FEATURES
)
df_labeled.select(out_cols).toPandas().to_csv(
    str(OUTPUT_DIR / "clustering_results.csv"), index=False, encoding="utf-8-sig", na_rep="")
print(f"Saved : clustering_results.csv ({df_labeled.count():,} rows)")

metrics = {"optimal_k": optimal_k, "silhouette": round(silhouette, 4),
           "inertia": round(inertia, 2), "davies_bouldin": round(davies_bouldin, 4),
           "n_cities": n_cities}
(OUTPUT_DIR / "metrics_clustering.json").write_text(json.dumps(metrics))
print(f"Metrics: {metrics}")

km_model.write().overwrite().save(str(OUTPUT_DIR / "model_clustering"))
print("Model saved.")

spark.stop()
