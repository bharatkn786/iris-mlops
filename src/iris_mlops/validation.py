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

    args = parser.parse_args()

    schema_path = f"{args.catalog}.{args.schema}"

    model_name = f"{schema_path}.iris_classifier_{args.suffix}"
    scoring_table = f"{schema_path}.iris_scoring_{args.suffix}"
    predictions_table = f"{schema_path}.iris_predictions_{args.suffix}"

    # Check Champion model

    mlflow.set_registry_uri("databricks-uc") 

    client = MlflowClient()

    champion = client.get_model_version_by_alias(model_name, "champion")

    print("Champion Version:", champion.version)

    # Read scoring and prediction tables

    scoring_data = read_delta_table(spark, scoring_table).toPandas()

    predictions = read_delta_table(spark, predictions_table).toPandas()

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

    print("Scoring Records:", len(scoring_data))
    print("Predictions:", len(predictions))
    print("All smoke tests passed successfully!")
