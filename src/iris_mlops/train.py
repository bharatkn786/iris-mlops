import argparse
import hashlib

import mlflow
import pandas as pd

from iris_mlops.data_ingestion import read_delta_table
from iris_mlops.mlflow_tracking import (
    log_model_artifacts,
    log_training_details,
    setup_experiment,
)
from iris_mlops.model import build_model, load_config
from iris_mlops.model_registry import (
    register_model,
    set_model_alias,
)
from iris_mlops.validation import FEATURES


def prepare_data(data):
    """Prepare features and target from validated CSV records."""

    X = pd.DataFrame([values for values, label in data.values()], columns=FEATURES)

    y = pd.Series([label for values, label in data.values()])

    return X, y


def train_model(X_train, y_train, config):
    """Build and train the classification pipeline."""

    model = build_model(config)

    model.fit(X_train, y_train)

    return model


def generate_data_fingerprint(dataframe):
    """Generate a fingerprint of the training dataset."""

    snapshot = dataframe.sort_values("row_id").to_csv(index=False)

    return hashlib.sha256(snapshot.encode("utf-8")).hexdigest()


def train_and_register_model():
    """Databricks job task for training and model registration."""

    from databricks.sdk.runtime import dbutils
    from pyspark.sql import SparkSession

    spark = SparkSession.builder.getOrCreate()

    # Receive parameters from DAB

    parser = argparse.ArgumentParser()

    parser.add_argument("--catalog", required=True)
    parser.add_argument("--schema", required=True)
    parser.add_argument("--suffix", required=True)
    parser.add_argument("--config-path", required=True)
    parser.add_argument("--git-commit", required=True)

    args = parser.parse_args()

    # Generate environment-specific names

    schema_path = f"{args.catalog}.{args.schema}"

    training_table = f"{schema_path}.iris_data_{args.suffix}"

    model_name = f"{schema_path}.iris_classifier_{args.suffix}"

    experiment_name = f"/Shared/iris_experiment_{args.suffix}"

    # Load model configuration

    config = load_config(args.config_path)

    # Read training data

    training_data = read_delta_table(spark, training_table).toPandas()

    X_train = training_data[list(FEATURES)].astype(float)
    y_train = training_data["species"]

    # Generate dataset fingerprint

    data_fingerprint = generate_data_fingerprint(training_data)

    # Configure MLflow

    mlflow.set_registry_uri("databricks-uc")

    setup_experiment(experiment_name)

    # Start training run

    with mlflow.start_run(run_name=f"{config['type']}_{args.suffix}") as run:
        model = train_model(X_train, y_train, config)

        log_training_details(
            config=config,
            training_table=training_table,
            data_fingerprint=data_fingerprint,
            git_commit=args.git_commit,
        )

        mlflow.log_metric("training_records", len(training_data))

        mlflow.set_tag("environment", args.suffix)

        model_uri = log_model_artifacts(model, X_train)

        run_id = run.info.run_id

    # Register model in Unity Catalog

    model_version = register_model(model_uri, model_name)

    # Assign Challenger alias

    set_model_alias(model_name, "challenger", model_version)

    # Pass outputs to downstream job tasks

    dbutils.jobs.taskValues.set(key="run_id", value=run_id)

    dbutils.jobs.taskValues.set(key="model_version", value=str(model_version))

    dbutils.jobs.taskValues.set(key="model_name", value=model_name)

    print("Training completed successfully!")
    print("Model Name:", model_name)
    print("Model Version:", model_version)
    print("MLflow Run ID:", run_id)
    print("Alias: challenger")
