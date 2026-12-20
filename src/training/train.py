"""Compare churn pipelines on a versioned local Gold snapshot."""

import argparse

from delta import DeltaTable
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from scripts.local_spark import create_spark
from .evaluate import evaluate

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


def train(frame):
    X = frame.drop(columns="Churn")
    y = frame["Churn"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED
    )
    print(f"Training rows: {len(X_train)}, test rows: {len(X_test)}")
    folds = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    results = []
    for name, classifier in candidates():
        pipeline = build_pipeline(classifier)
        probabilities = cross_val_predict(
            pipeline, X_train, y_train, cv=folds, method="predict_proba"
        )[:, 1]
        metrics = evaluate(y_train, probabilities)
        print("Out-of-fold", name, metrics)
        results.append((metrics["roc_auc"], name, pipeline))

    # Select on training folds before evaluating the winner on the test set.
    _, name, winner = max(results, key=lambda result: result[0])
    winner.fit(X_train, y_train)
    metrics = evaluate(y_test, winner.predict_proba(X_test)[:, 1])
    print("Held-out test", name, metrics)
    return winner, metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gold-version", type=int, help="Delta version (default: latest)")
    args = parser.parse_args()
    data, version = load_gold(args.gold_version)
    print(f"Gold version: {version}")
    train(data)
