# registered Champion model se incoming scoring data par predictions generate karna hai.

import argparse
from datetime import UTC, datetime

import mlflow
from mlflow import MlflowClient

from iris_mlops.data_ingestion import (
    read_delta_table,
    write_delta_table,
)
from iris_mlops.validation import FEATURES, validate_predictions


def generate_batch_predictions(scoring_dataframe, model_name):
    """Generate predictions using the current Champion."""

    client = MlflowClient()

    champion_version = client.get_model_version_by_alias(model_name, "champion").version

    model_uri = f"models:/{model_name}/{champion_version}"

    champion_model = mlflow.sklearn.load_model(model_uri)

    features = scoring_dataframe[list(FEATURES)].astype(float)

    predictions = champion_model.predict(features)

    prediction_dataframe = scoring_dataframe.copy()

    prediction_dataframe["predicted_species"] = predictions
    prediction_dataframe["model_name"] = model_name
    prediction_dataframe["model_version"] = str(champion_version)
    prediction_dataframe["scored_at"] = datetime.now(UTC)

    return prediction_dataframe


def run_batch_inference():
    """Execute batch inference as a Databricks job task."""

    from pyspark.sql import SparkSession

    spark = SparkSession.builder.getOrCreate()

    parser = argparse.ArgumentParser()

    parser.add_argument("--catalog", required=True)
    parser.add_argument("--schema", required=True)
    parser.add_argument("--suffix", required=True)

    parser.add_argument(
        "--test-profile", choices=["smoke", "integration", "production"], required=True
    )
    parser.add_argument("--expected-scoring-rows", type=int, required=True)

    args = parser.parse_args()

    mlflow.set_registry_uri("databricks-uc")

    # Define object names

    schema_path = f"{args.catalog}.{args.schema}"

    model_name = f"{schema_path}.iris_classifier_{args.suffix}"

    scoring_table = f"{schema_path}.iris_scoring_{args.suffix}"

    predictions_table = f"{schema_path}.iris_predictions_{args.suffix}"

    # Read scoring data

    scoring_data = read_delta_table(spark, scoring_table).toPandas()

    # Generate predictions

    predictions = generate_batch_predictions(scoring_data, model_name)

    # Recheck the alias in case the Champion changed during scoring.
    champion = MlflowClient().get_model_version_by_alias(model_name, "champion")
    validate_predictions(scoring_data, predictions, model_name, champion, args)

    # Convert Pandas DataFrame to Spark DataFrame

    predictions_df = spark.createDataFrame(predictions)

    # Save predictions

    write_delta_table(predictions_df, predictions_table)

    print("Batch inference completed successfully!")
    print("Model:", model_name)
    print("Prediction count:", len(predictions))
    print("Output table:", predictions_table)
