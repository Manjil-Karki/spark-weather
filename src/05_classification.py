"""Random Forest classifier for weather condition prediction."""
import sys
import json
import socket
import getpass
from pathlib import Path
from datetime import datetime, timezone

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import (
    get_spark, CLEANED_CSV, OUTPUT_DIR,
    CLASSIFICATION_FEATURES, RANDOM_SEED, TRAIN_RATIO, TOP_N_CONDITIONS,
    RF_NUM_TREES, RF_MAX_DEPTH,
)
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler, StringIndexer, IndexToString
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.mllib.evaluation import MulticlassMetrics
from pyspark.sql import functions as F
import pandas as pd
import gc

print(f"Host: {socket.gethostname()}  User: {getpass.getuser()}")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
spark = get_spark("WeatherClassification")
spark.sparkContext.setLogLevel("WARN")

df = spark.read.csv(str(CLEANED_CSV), header=True, inferSchema=True)

top_conds = [
    r["condition_text"] for r in (
        df.groupBy("condition_text").count()
          .orderBy("count", ascending=False)
          .limit(TOP_N_CONDITIONS).collect()
    )
]
print(f"Top {TOP_N_CONDITIONS} conditions: {top_conds}")

df = df.filter(F.col("condition_text").isin(top_conds))
df = df.dropna(subset=CLASSIFICATION_FEATURES + ["condition_text"])
print(f"Rows: {df.count():,}\n")

# Partly Cloudy (~38%) and Sunny (~32%) dominate; clamped [1.0, 2.0] weights avoid
# over-penalising majority classes while boosting minority recall
n_total   = df.count()
n_classes = TOP_N_CONDITIONS
class_counts = {r["condition_text"]: r["count"]
                for r in df.groupBy("condition_text").count().collect()}
print("Class distribution and weights:")
weight_expr = F.lit(1.0)
for cond, cnt in sorted(class_counts.items(), key=lambda x: x[1], reverse=True):
    w = max(1.0, min(2.0, n_total / (n_classes * cnt)))
    print(f"  {cond:<30s}  {cnt:>7,}  weight={w:.3f}")
    weight_expr = F.when(F.col("condition_text") == cond, F.lit(w)).otherwise(weight_expr)
df = df.withColumn("class_weight", weight_expr)
print()

# Fit indexer on full dataset so test-set labels don't cause handleInvalid errors
indexer_model = StringIndexer(inputCol="condition_text", outputCol="label", handleInvalid="skip").fit(df)
labels = indexer_model.labels
print(f"Classes ({len(labels)}): {labels}")

converter = IndexToString(inputCol="prediction", outputCol="predicted_condition", labels=labels)
assembler = VectorAssembler(inputCols=CLASSIFICATION_FEATURES, outputCol="features", handleInvalid="skip")
rf = RandomForestClassifier(
    featuresCol="features", labelCol="label", predictionCol="prediction",
    weightCol="class_weight",
    numTrees=RF_NUM_TREES, maxDepth=RF_MAX_DEPTH,
    maxBins=32, subsamplingRate=0.8, minInstancesPerNode=5, seed=RANDOM_SEED,
)
pipeline = Pipeline(stages=[indexer_model, assembler, rf, converter])

# Temporal split — random split leaks future labels into training
df = df.withColumn("_ts", F.unix_timestamp("last_updated").cast("double"))
cutoff = df.approxQuantile("_ts", [TRAIN_RATIO], 0.01)[0]
train = df.filter(F.col("_ts") <= cutoff).drop("_ts")
test  = df.filter(F.col("_ts") >  cutoff).drop("_ts")
cutoff_dt = datetime.fromtimestamp(cutoff, tz=timezone.utc).strftime("%Y-%m-%d")
n_train, n_test = train.count(), test.count()
print(f"\nSplit at {cutoff_dt}  Train: {n_train:,}  Test: {n_test:,}")

print("\nClass distribution shift (train vs test):")
train_dist = {r["condition_text"]: r["count"] / n_train for r in train.groupBy("condition_text").count().collect()}
test_dist  = {r["condition_text"]: r["count"] / n_test  for r in test.groupBy("condition_text").count().collect()}
print(f"  {'Condition':<30s}  {'Train%':>7}  {'Test%':>7}  {'Shift':>8}")
for cond in sorted(top_conds):
    tr = train_dist.get(cond, 0.0) * 100
    te = test_dist.get(cond, 0.0) * 100
    print(f"  {cond:<30s}  {tr:>6.2f}%  {te:>6.2f}%  {te - tr:>+7.2f}pp")
print()

print(f"Fitting RF (numTrees={RF_NUM_TREES}, maxDepth={RF_MAX_DEPTH})...")
rf_model = pipeline.fit(train)
preds = rf_model.transform(test)

evaluator = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction")
accuracy  = evaluator.evaluate(preds, {evaluator.metricName: "accuracy"})
f1        = evaluator.evaluate(preds, {evaluator.metricName: "f1"})
precision = evaluator.evaluate(preds, {evaluator.metricName: "weightedPrecision"})
recall    = evaluator.evaluate(preds, {evaluator.metricName: "weightedRecall"})

print(f"Test  Accuracy={accuracy:.4f}  F1={f1:.4f}  Precision={precision:.4f}  Recall={recall:.4f}")

train_preds    = rf_model.transform(train)
train_accuracy = evaluator.evaluate(train_preds, {evaluator.metricName: "accuracy"})
train_f1       = evaluator.evaluate(train_preds, {evaluator.metricName: "f1"})

print(f"Train Accuracy={train_accuracy:.4f}  F1={train_f1:.4f}")
print(f"Gap   Accuracy={train_accuracy - accuracy:+.4f}  F1={train_f1 - f1:+.4f}")

print("\nPer-class metrics (test set):")
metrics_rdd = (preds
               .select(F.col("prediction").cast("double"), F.col("label").cast("double"))
               .rdd.map(tuple))
mc_metrics   = MulticlassMetrics(metrics_rdd)
support_dict = {int(r["label"]): r["count"] for r in preds.groupBy("label").count().collect()}
print(f"  {'Condition':<30s}  {'Precision':>10}  {'Recall':>8}  {'F1':>8}  {'Support':>8}")
for i, label_name in enumerate(labels):
    p = mc_metrics.precision(float(i))
    r = mc_metrics.recall(float(i))
    f = mc_metrics.fMeasure(float(i))
    n = support_dict.get(i, 0)
    print(f"  {label_name:<30s}  {p:>10.4f}  {r:>8.4f}  {f:>8.4f}  {n:>8,}")

macro_f1 = sum(mc_metrics.fMeasure(float(i)) for i in range(len(labels))) / len(labels)
print(f"\n  Macro F1: {macro_f1:.4f}  Weighted F1: {f1:.4f}")

print("\nConfusion Matrix (rows=Actual, cols=Predicted):")
cm_pdf = preds.select("condition_text", "predicted_condition").toPandas()
cm = pd.crosstab(cm_pdf["condition_text"], cm_pdf["predicted_condition"],
                 rownames=["Actual"], colnames=["Predicted"])
for lbl in labels:
    if lbl not in cm.columns: cm[lbl] = 0
    if lbl not in cm.index:   cm.loc[lbl] = 0
cm = cm[sorted(cm.columns)].reindex(sorted(cm.index)).fillna(0).astype(int)
print(cm.to_string())

print("\nFeature importances:")
rf_stage = rf_model.stages[2]
for name, imp in sorted(zip(CLASSIFICATION_FEATURES, rf_stage.featureImportances),
                         key=lambda x: x[1], reverse=True):
    print(f"  {name:<40s}  {imp:.4f}  {'█' * int(imp * 40)}")

out_cols = [c for c in ["country", "last_updated", "condition_text", "predicted_condition"] if c in preds.columns]
preds.select(out_cols).toPandas().to_csv(
    str(OUTPUT_DIR / "predictions_classification.csv"), index=False, encoding="utf-8-sig", na_rep="")
print(f"\nSaved : predictions_classification.csv")

metrics = {
    "accuracy": round(accuracy, 4), "f1": round(f1, 4), "macro_f1": round(macro_f1, 4),
    "precision": round(precision, 4), "recall": round(recall, 4),
    "train_accuracy": round(train_accuracy, 4), "train_f1": round(train_f1, 4),
}
(OUTPUT_DIR / "metrics_classification.json").write_text(json.dumps(metrics))
print(f"Metrics: {metrics}")

rf_model.write().overwrite().save(str(OUTPUT_DIR / "model_classification"))
print("Model saved.")

# Hyperparameter sensitivity check on a 30% sample
del rf_model
gc.collect()
spark._jvm.System.gc()

print("\nHyperparameter sensitivity (numTrees 50/100, 30% sample):")
sample_train = train.sample(fraction=0.3, seed=RANDOM_SEED)
samp_train, samp_val = sample_train.randomSplit([0.8, 0.2], seed=RANDOM_SEED)
tvs_eval = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="accuracy")
for nt in [50, 100]:
    rf_tmp   = RandomForestClassifier(
        featuresCol="features", labelCol="label", predictionCol="prediction",
        weightCol="class_weight", numTrees=nt, maxDepth=10,
        maxBins=32, subsamplingRate=0.8, minInstancesPerNode=5, seed=RANDOM_SEED,
    )
    pipe_tmp = Pipeline(stages=[indexer_model, assembler, rf_tmp, converter])
    m_tmp    = pipe_tmp.fit(samp_train)
    val_acc  = tvs_eval.evaluate(m_tmp.transform(samp_val))
    print(f"  numTrees={nt}  maxDepth=10  val_acc={val_acc:.4f}")
    del m_tmp, rf_tmp, pipe_tmp
    gc.collect()

print(f"  numTrees={RF_NUM_TREES}  (production)")

spark.stop()
