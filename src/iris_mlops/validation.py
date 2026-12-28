"""Validate Iris records before any model training."""

import argparse
import csv
from math import isfinite

FEATURES = ("sepal_length", "sepal_width", "petal_length", "petal_width")
SPECIES = {"setosa", "versicolor", "virginica"}


def read_iris(path, *, labelled=True):
    required = {"row_id", *FEATURES}
    if labelled:
        required.add("species")
    rows = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if sorted(reader.fieldnames or []) != sorted(required):
            raise ValueError(f"{path.name}: invalid columns")
        for line, row in enumerate(reader, 2):
            if None in row or not all(row.values()):
                raise ValueError(f"{path.name}:{line}: missing or extra field")
            key = int(row["row_id"])
            if key in rows:
                raise ValueError(f"{path.name}:{line}: duplicate row_id {key}")
            values = tuple(float(row[f]) for f in FEATURES)
            if not all(isfinite(v) and v > 0 for v in values):
                raise ValueError(f"{path.name}:{line}: invalid measurement")
            rows[key] = (values, row.get("species"))
    if not rows or (labelled and {y for _, y in rows.values()} != SPECIES):
        raise ValueError(f"{path.name}: empty or incorrect species set")
    return rows


def check_splits(train, validation, holdout):
    if (
        train.keys() & validation.keys()
        or train.keys() & holdout.keys()
        or validation.keys() & holdout.keys()
    ):
        raise ValueError("row_id overlap across training, validation and holdout")


def check_pipeline_integration(
    spark, client, schema_path, suffix, model_name, champion, args
):
    """Verify input counts, MLflow run, registry and promotion decision."""

    expected_counts = {
        "data": args.expected_training_rows,
        "validation": args.expected_validation_rows,
        "holdout": args.expected_holdout_rows,
        "scoring": args.expected_scoring_rows,
    }

    for dataset, expected in expected_counts.items():
        table = f"{schema_path}.iris_{dataset}_{suffix}"
        actual = spark.table(table).count()

        if actual != expected:
            raise ValueError(f"{table}: expected {expected} rows, got {actual}")

        print(f"PASS: {table} has {actual} rows")

    # Verify the exact model version registered by this job run
    challenger = client.get_model_version(model_name, args.model_version)

    if challenger.run_id != args.run_id:
        raise ValueError("Registered model and training run IDs differ")

    run = client.get_run(args.run_id)

    if run.data.tags.get("quality_gate") != "True":
        raise ValueError("MLflow quality gate did not pass")

    required_metrics = {"accuracy", "macro_f1"}
    missing = required_metrics - set(run.data.metrics)

    if missing:
        raise ValueError(f"Missing MLflow metrics: {missing}")

    print("PASS: Registered version matches the validated MLflow run")

    # Verify the promotion decision for this run
    log_table = f"{schema_path}.iris_promotion_log_{suffix}"

    decisions = spark.table(log_table).where(f"run_id = '{args.run_id}'").toPandas()

    if len(decisions) != 1:
        raise ValueError(f"Expected one promotion decision, got {len(decisions)}")

    decision = decisions.iloc[0]

    if (
        decision["model_name"] != model_name
        or str(decision["challenger_version"]) != args.model_version
    ):
        raise ValueError("Promotion log refers to a different model or version")

    if decision["promoted"]:
        expected_champion = args.model_version
    else:
        expected_champion = str(decision["previous_champion_version"])

    if str(champion.version) != expected_champion:
        raise ValueError("Champion alias does not match the promotion decision")

    print("PASS: Champion matches promotion history")
    print("Promotion reason:", decision["reason"])


def validate_predictions(scoring_data, predictions, model_name, champion, args):
    """Check batch predictions before and after writing to Delta."""

    # Verify prediction count

    if scoring_data.empty:
        raise ValueError("Scoring dataset is empty")

    if len(scoring_data) != len(predictions):
        raise ValueError("Prediction count mismatch")

    # Verify record IDs

    if sorted(scoring_data["row_id"]) != sorted(predictions["row_id"]):
        raise ValueError("Prediction row IDs do not match")

    # Verify prediction values

    if not predictions["predicted_species"].isin(SPECIES).all():
        raise ValueError("Invalid or missing predictions")

    # Verify correct Champion version

    if not predictions["model_version"].astype(str).eq(str(champion.version)).all():
        raise ValueError("Predictions used an incorrect model version")

    if args.test_profile == "production":
        if len(scoring_data) != args.expected_scoring_rows:
            raise ValueError("Unexpected scoring batch size")

        if not predictions["model_name"].eq(model_name).fillna(False).all():
            raise ValueError("Predictions came from an unexpected model")

        print("Production batch checks passed")


def run_smoke_tests():
    """Verify Champion availability and prediction completeness."""

    import mlflow
    from mlflow import MlflowClient
    from pyspark.sql import SparkSession

    from iris_mlops.data_ingestion import read_delta_table

    spark = SparkSession.builder.getOrCreate()

    parser = argparse.ArgumentParser()

    parser.add_argument("--catalog", required=True)
    parser.add_argument("--schema", required=True)
    parser.add_argument("--suffix", required=True)

    # Training-related parameters

    parser.add_argument("--run-id")
    parser.add_argument("--model-version")
    parser.add_argument("--expected-training-rows", type=int)
    parser.add_argument("--expected-validation-rows", type=int)
    parser.add_argument("--expected-holdout-rows", type=int)

    # Prediction-related parameters

    parser.add_argument("--expected-scoring-rows", type=int, required=True)
    parser.add_argument(
        "--test-profile",
        choices=["smoke", "integration", "production"],
        required=True,
    )

    args = parser.parse_args()

    # Require training parameters for integration testing

    if args.test_profile == "integration":
        required_params = {
            "--run-id": args.run_id,
            "--model-version": args.model_version,
            "--expected-training-rows": args.expected_training_rows,
            "--expected-validation-rows": args.expected_validation_rows,
            "--expected-holdout-rows": args.expected_holdout_rows,
        }

        for parameter, value in required_params.items():
            if value is None:
                parser.error(f"{parameter} is required for integration testing")

    schema_path = f"{args.catalog}.{args.schema}"

    model_name = f"{schema_path}.iris_classifier_{args.suffix}"
    scoring_table = f"{schema_path}.iris_scoring_{args.suffix}"
    predictions_table = f"{schema_path}.iris_predictions_{args.suffix}"

    # Check Champion model

    mlflow.set_registry_uri("databricks-uc")

    client = MlflowClient()

    champion = client.get_model_version_by_alias(model_name, "champion")

    print("Champion Version:", champion.version)
    print("Test profile:", args.test_profile)

    # Run integration tests

    if args.test_profile == "integration":
        check_pipeline_integration(
            spark, client, schema_path, args.suffix, model_name, champion, args
        )

    # Read scoring and prediction tables

    scoring_data = read_delta_table(spark, scoring_table).toPandas()

    predictions = read_delta_table(spark, predictions_table).toPandas()

    # Validate batch predictions

    validate_predictions(scoring_data, predictions, model_name, champion, args)

    print("Scoring Records:", len(scoring_data))
    print("Predictions:", len(predictions))
    print("All checks passed successfully!")
