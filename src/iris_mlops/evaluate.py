import argparse

import mlflow
import mlflow.sklearn
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score

from iris_mlops.data_ingestion import read_delta_table
from iris_mlops.mlflow_tracking import log_evaluation_metrics
from iris_mlops.validation import FEATURES


def evaluate_model(model, X, y):

    predictions = model.predict(X)

    classes = model.classes_

    accuracy = accuracy_score(y, predictions)

    macro_f1 = f1_score(y, predictions, average="macro")

    recall = recall_score(y, predictions, labels=classes, average=None, zero_division=0)

    cm = confusion_matrix(y, predictions, labels=classes)

    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "recall_per_class": dict(zip(classes, recall)),
        "confusion_matrix": cm,
    }


def check_quality_gates(metrics, min_accuracy, min_recall):

    accuracy_pass = metrics["accuracy"] >= min_accuracy

    recall_pass = all(
        value >= min_recall for value in metrics["recall_per_class"].values()
    )

    return accuracy_pass and recall_pass


def validate_model():
    """Execute model validation as a Databricks job task."""

    from pyspark.sql import SparkSession

    spark = SparkSession.builder.getOrCreate()

    parser = argparse.ArgumentParser()

    parser.add_argument("--catalog", required=True)
    parser.add_argument("--schema", required=True)
    parser.add_argument("--suffix", required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--model-version", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--min-accuracy", type=float, required=True)
    parser.add_argument("--min-recall", type=float, required=True)

    args = parser.parse_args()

    # Read validation Delta Table
    validation_table = f"{args.catalog}.{args.schema}.iris_validation_{args.suffix}"

    validation_data = read_delta_table(spark, validation_table).toPandas()

    X_val = validation_data[list(FEATURES)].astype(float)
    y_val = validation_data["species"]

    # Load exact registered model version
    mlflow.set_registry_uri("databricks-uc")

    model_uri = f"models:/{args.model_name}/{args.model_version}"

    model = mlflow.sklearn.load_model(model_uri)

    # Calculate performance metrics
    metrics = evaluate_model(model, X_val, y_val)

    # Check quality gates
    passed = check_quality_gates(metrics, args.min_accuracy, args.min_recall)

    # Log results in the same MLflow training run
    with mlflow.start_run(run_id=args.run_id):
        log_evaluation_metrics(model, metrics)

        mlflow.set_tag("quality_gate", str(passed))

    print("Accuracy:", metrics["accuracy"])
    print("Macro F1:", metrics["macro_f1"])
    print("Recall:", metrics["recall_per_class"])
    print("Quality Gate Passed:", passed)

    if not passed:
        raise ValueError("Model failed quality gates")
