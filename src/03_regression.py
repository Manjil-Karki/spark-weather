"""Linear Regression (baseline) and GBT regression for temperature prediction."""
import sys
import json
import socket
import getpass
from pathlib import Path
from datetime import datetime, timezone

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import (
    get_spark, CLEANED_CSV, OUTPUT_DIR,
    REGRESSION_FEATURES, RANDOM_SEED, TRAIN_RATIO,
    GBT_MAX_ITER, GBT_MAX_DEPTH,
)
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.regression import LinearRegression, GBTRegressor
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder
from pyspark.sql import functions as F

print(f"Host: {socket.gethostname()}  User: {getpass.getuser()}")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
spark = get_spark("WeatherRegression")
spark.sparkContext.setLogLevel("WARN")

df = spark.read.csv(str(CLEANED_CSV), header=True, inferSchema=True)
df = df.dropna(subset=REGRESSION_FEATURES + ["temperature_celsius"])
print(f"Rows: {df.count():,}  Features: {len(REGRESSION_FEATURES)}\n")

# Temporal split — random split would leak future data into training
df = df.withColumn("_ts", F.unix_timestamp("last_updated").cast("double"))
cutoff = df.approxQuantile("_ts", [TRAIN_RATIO], 0.01)[0]
train = df.filter(F.col("_ts") <= cutoff).drop("_ts")
test  = df.filter(F.col("_ts") >  cutoff).drop("_ts")
cutoff_dt = datetime.fromtimestamp(cutoff, tz=timezone.utc).strftime("%Y-%m-%d")
print(f"Split at {cutoff_dt}  Train: {train.count():,}  Test: {test.count():,}\n")

evaluator = RegressionEvaluator(labelCol="temperature_celsius", predictionCol="prediction")


def eval_set(model, df_eval, label=""):
    preds = model.transform(df_eval)
    rmse = evaluator.evaluate(preds, {evaluator.metricName: "rmse"})
    mae  = evaluator.evaluate(preds, {evaluator.metricName: "mae"})
    r2   = evaluator.evaluate(preds, {evaluator.metricName: "r2"})
    print(f"  [{label}]  RMSE={rmse:.4f}  MAE={mae:.4f}  R²={r2:.4f}")
    return preds, rmse, mae, r2


print("Model 1 — Linear Regression")

# StandardScaler needed: LR gradient descent is sensitive to feature magnitude differences
assembler_lr = VectorAssembler(inputCols=REGRESSION_FEATURES, outputCol="raw_features", handleInvalid="skip")
scaler = StandardScaler(inputCol="raw_features", outputCol="features", withMean=True, withStd=True)
lr = LinearRegression(
    featuresCol="features", labelCol="temperature_celsius", predictionCol="prediction",
    maxIter=200, regParam=0.01, elasticNetParam=0.0,
)
lr_pipeline = Pipeline(stages=[assembler_lr, scaler, lr])

param_grid = (
    ParamGridBuilder()
    .addGrid(lr.regParam,        [0.0, 0.01, 0.1])
    .addGrid(lr.elasticNetParam, [0.0, 0.5])
    .build()
)
cv = CrossValidator(estimator=lr_pipeline, estimatorParamMaps=param_grid,
                    evaluator=evaluator, numFolds=3, seed=RANDOM_SEED)
print("3-fold CV (6 configs × 3 folds)...")
cv_model    = cv.fit(train)
lr_model    = cv_model.bestModel
best_lr_stg = lr_model.stages[-1]
best_reg    = best_lr_stg.getRegParam()
best_enet   = best_lr_stg.getElasticNetParam()
print(f"Best params: regParam={best_reg}  elasticNetParam={best_enet}")

print("\nCV grid scores (fold-average RMSE):")
print(f"  {'regParam':>10}  {'elasticNet':>10}  {'Avg RMSE':>10}")
for params, avg_rmse in sorted(zip(param_grid, cv_model.avgMetrics), key=lambda x: x[1]):
    mark = " *" if (params[lr.regParam] == best_reg and params[lr.elasticNetParam] == best_enet) else ""
    print(f"  {params[lr.regParam]:>10}  {params[lr.elasticNetParam]:>10}  {avg_rmse:>10.4f}{mark}")

print("\nLR train vs test:")
_, lr_rmse_tr, lr_mae_tr, lr_r2_tr = eval_set(lr_model, train, "TRAIN")
lr_test_preds, lr_rmse, lr_mae, lr_r2 = eval_set(lr_model, test,  "TEST")

print(f"\nLR Intercept: {best_lr_stg.intercept:.4f}")
print("LR Coefficients (by |coef|):")
for feat, coef in sorted(zip(REGRESSION_FEATURES, best_lr_stg.coefficients.toArray()),
                          key=lambda x: abs(x[1]), reverse=True):
    print(f"  {feat:<40s}  {coef:>+12.4f}")

lr_model.write().overwrite().save(str(OUTPUT_DIR / "model_regression_lr"))
print("LR model saved.\n")

print("Model 2 — GBT Regression")

assembler_gbt = VectorAssembler(inputCols=REGRESSION_FEATURES, outputCol="features", handleInvalid="skip")
gbt = GBTRegressor(
    featuresCol="features", labelCol="temperature_celsius", predictionCol="prediction",
    maxIter=GBT_MAX_ITER, maxDepth=GBT_MAX_DEPTH,
    stepSize=0.1, subsamplingRate=0.8, seed=RANDOM_SEED,
)
gbt_pipeline = Pipeline(stages=[assembler_gbt, gbt])

print(f"Fitting GBT (maxIter={GBT_MAX_ITER}, maxDepth={GBT_MAX_DEPTH})...")
gbt_model = gbt_pipeline.fit(train)

print("GBT train vs test:")
_, gbt_rmse_tr, gbt_mae_tr, gbt_r2_tr = eval_set(gbt_model, train, "TRAIN")
gbt_test_preds, gbt_rmse, gbt_mae, gbt_r2 = eval_set(gbt_model, test,  "TEST")

gbt_test_with_resid = gbt_test_preds.withColumn(
    "residual", F.col("temperature_celsius") - F.col("prediction")
)
res_stats = gbt_test_with_resid.agg(
    F.mean("residual").alias("mean"),
    F.stddev("residual").alias("std"),
    F.skewness("residual").alias("skew"),
).collect()[0]
print(f"\nResiduals — mean={res_stats['mean']:+.4f}  std={res_stats['std']:.4f}  skew={res_stats['skew']:+.4f}")

season_expr = (
    F.when(F.month("last_updated").isin(12, 1, 2), F.lit("DJF"))
     .when(F.month("last_updated").isin(3, 4, 5),  F.lit("MAM"))
     .when(F.month("last_updated").isin(6, 7, 8),  F.lit("JJA"))
     .otherwise(F.lit("SON"))
)
gbt_test_with_resid = gbt_test_with_resid.withColumn("season", season_expr)
print("\nResiduals by season:")
print(f"  {'Season':>6}  {'Mean err':>10}  {'Std':>8}  {'N':>8}")
for row in (gbt_test_with_resid.groupBy("season")
            .agg(F.mean("residual").alias("mean_err"),
                 F.stddev("residual").alias("std_err"),
                 F.count("*").alias("n"))
            .orderBy("season").collect()):
    print(f"  {row['season']:>6}  {row['mean_err']:>+10.4f}  {row['std_err']:>8.4f}  {row['n']:>8,}")

print("\nGBT Feature importances:")
gbt_stg = gbt_model.stages[-1]
for name, imp in sorted(zip(REGRESSION_FEATURES, gbt_stg.featureImportances),
                         key=lambda x: x[1], reverse=True):
    print(f"  {name:<40s}  {imp:.4f}  {'█' * int(imp * 40)}")

print(f"\nSummary (test set):")
print(f"  LR   RMSE={lr_rmse:.4f}  R²(test)={lr_r2:.4f}  R²(train)={lr_r2_tr:.4f}  gap={lr_r2_tr - lr_r2:+.4f}")
print(f"  GBT  RMSE={gbt_rmse:.4f}  R²(test)={gbt_r2:.4f}  R²(train)={gbt_r2_tr:.4f}  gap={gbt_r2_tr - gbt_r2:+.4f}")
print(f"  GBT gain over LR: +{gbt_r2 - lr_r2:.4f}\n")

pred_out = gbt_test_with_resid.select(
    *[c for c in ["country", "location_name", "last_updated"] if c in gbt_test_with_resid.columns],
    "temperature_celsius", "prediction", "residual",
)
out_path = OUTPUT_DIR / "predictions_regression.csv"
pred_out.toPandas().to_csv(str(out_path), index=False, encoding="utf-8-sig", na_rep="")
print(f"Saved : {out_path}")

metrics = {
    "lr_r2": round(lr_r2, 4), "lr_rmse": round(lr_rmse, 4), "lr_mae": round(lr_mae, 4),
    "lr_r2_train": round(lr_r2_tr, 4), "lr_best_regParam": best_reg, "lr_best_elasticNetParam": best_enet,
    "r2": round(gbt_r2, 4), "rmse": round(gbt_rmse, 4), "mae": round(gbt_mae, 4),
    "gbt_r2_train": round(gbt_r2_tr, 4),
}
(OUTPUT_DIR / "metrics_regression.json").write_text(json.dumps(metrics))
print(f"Metrics: {metrics}")

gbt_model.write().overwrite().save(str(OUTPUT_DIR / "model_regression"))
print("GBT model saved.")

spark.stop()
