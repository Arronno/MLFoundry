"""Compare churn pipelines on a versioned local Gold snapshot."""

import argparse

import mlflow
from delta import DeltaTable
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from scripts.local_spark import create_spark
from .evaluate import evaluate
from .tracking import configure_tracking, log_evaluation, log_pipeline

GOLD = "data/delta/gold"
SEED = 42


def load_gold(version):
    spark = create_spark("Training")
    try:
        if version is None:
            version = DeltaTable.forPath(spark, GOLD).history(1).first()["version"]
        frame = spark.read.format("delta").option("versionAsOf", version).load(GOLD).toPandas()
    finally:
        spark.stop()

    # Spark has no guaranteed row order. Stabilize the input to the seeded split.
    return frame.sort_values(list(frame.columns), ignore_index=True), version


def build_pipeline(classifier):
    # Fit both transformers inside each fold. Unseen categories map to all zeros.
    preprocess = ColumnTransformer([
        ("numeric", StandardScaler(), make_column_selector(dtype_include="number")),
        ("categorical", OneHotEncoder(handle_unknown="ignore"),
         make_column_selector(dtype_exclude="number")),
    ], sparse_threshold=0)
    return Pipeline([("preprocess", preprocess), ("classifier", classifier)])


def candidates():
    for strength in (10.0, 1.0):
        yield f"LogisticRegression alpha={strength}", LogisticRegression(
            alpha=strength, max_iter=1000, random_state=SEED
        )
    for depth in (3, 5):
        yield f"XGBoost max_depth={depth}", XGBClassifier(
            max_depth=depth, n_estimators=100, learning_rate=0.1,
            random_state=SEED, n_jobs=2, tree_method="hist",
        )


def train(frame, version):
    X = frame.drop(columns="Churn")
    y = frame["Churn"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED
    )
    folds = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    params = {
        "gold_version": version, "seed": SEED, "folds": folds.n_splits,
        "train_rows": len(X_train), "test_rows": len(X_test), "threshold": 0.5,
    }
    mlflow.log_params(params)
    results = []
    for name, classifier in candidates():
        with mlflow.start_run(run_name=name, nested=True) as run:
            mlflow.log_params(params)
            mlflow.log_param("model_type", type(classifier).__name__)
            mlflow.log_params(classifier.get_params())
            pipeline = build_pipeline(classifier)
            probabilities = cross_val_predict(
                pipeline, X_train, y_train, cv=folds, method="predict_proba"
            )[:, 1]
            metrics = evaluate(y_train, probabilities)
            log_evaluation("validation", metrics)
            print("Out-of-fold", name, metrics)

            # Cross-validation fits clones. Fit the pipeline itself before saving it.
            pipeline.fit(X_train, y_train)
            model = log_pipeline(pipeline, X_train)
            results.append((metrics["roc_auc"], name, run.info.run_id, model.model_uri))

    score, name, run_id, uri = max(results, key=lambda result: result[0])
    mlflow.set_tags({"selected_model": name, "selected_run_id": run_id, "model_uri": uri})
    mlflow.log_metric("best_validation_roc_auc", score)

    # Test the exact artifact saved by this run, including its fitted preprocessing.
    winner = mlflow.sklearn.load_model(uri)
    metrics = evaluate(y_test, winner.predict_proba(X_test)[:, 1])
    return winner, metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gold-version", type=int, help="Delta version (default: latest)")
    tracking = parser.add_mutually_exclusive_group()
    tracking.add_argument("--databricks", action="store_true", help="Use Databricks environment credentials")
    tracking.add_argument("--databricks-profile", help="Use a named Databricks CLI profile")
    args = parser.parse_args()
    configure_tracking(args.databricks_profile, databricks=args.databricks)
    data, version = load_gold(args.gold_version)
    with mlflow.start_run(run_name=f"training-gold-v{version}") as run:
        winner, metrics = train(data, version)
        log_evaluation("test", metrics)
        print("Held-out test", winner.named_steps["classifier"].__class__.__name__, metrics)
        print(f"MLflow run: {run.info.run_id}")


if __name__ == "__main__":
    main()
