import argparse
from datetime import UTC, datetime

import mlflow
import mlflow.sklearn
from mlflow import MlflowClient

from iris_mlops.data_ingestion import read_delta_table
from iris_mlops.evaluate import evaluate_model
from iris_mlops.model_registry import set_model_alias
from iris_mlops.validation import FEATURES


def should_promote(
    challenger_metrics, champion_metrics, min_improvement=0.01, max_recall_drop=0.10
):

    # First deployment
    if champion_metrics is None:
        return True, "No existing champion"

    # Compare Macro F1
    f1_improvement = challenger_metrics["macro_f1"] - champion_metrics["macro_f1"]

    if f1_improvement < min_improvement - 1e-12:
        return False, "Insufficient Macro F1 improvement"

    # Compare recall for each class
    for species, old_recall in champion_metrics["recall_per_class"].items():
        new_recall = challenger_metrics["recall_per_class"][species]

        recall_drop = old_recall - new_recall

        if recall_drop > max_recall_drop + 1e-12:
            return False, f"Recall dropped for {species}"

    return True, "Challenger outperformed champion"


def promote_model():
    """Compare Champion and Challenger and update model aliases."""

    from pyspark.sql import SparkSession

    spark = SparkSession.builder.getOrCreate()

    parser = argparse.ArgumentParser()

    parser.add_argument("--catalog", required=True)
    parser.add_argument("--schema", required=True)
    parser.add_argument("--suffix", required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--model-version", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--min-improvement", type=float, required=True)
    parser.add_argument("--max-recall-drop", type=float, required=True)

    args = parser.parse_args()

    mlflow.set_registry_uri("databricks-uc")

    client = MlflowClient()

    schema_path = f"{args.catalog}.{args.schema}"

    holdout_table = f"{schema_path}.iris_holdout_{args.suffix}"

    promotion_log_table = f"{schema_path}.iris_promotion_log_{args.suffix}"

    # Verify quality gate from Task 3

    run = client.get_run(args.run_id)

    if run.data.tags.get("quality_gate") != "True":
        raise ValueError("Quality gate has not passed")

    # Read holdout data

    holdout_data = read_delta_table(spark, holdout_table).toPandas()

    X_holdout = holdout_data[list(FEATURES)].astype(float)
    y_holdout = holdout_data["species"]

    # Load and evaluate Challenger

    challenger_uri = f"models:/{args.model_name}/{args.model_version}"

    challenger_model = mlflow.sklearn.load_model(challenger_uri)

    challenger_metrics = evaluate_model(challenger_model, X_holdout, y_holdout)

    # Check for existing Champion

    registered_model = client.get_registered_model(args.model_name)

    aliases = registered_model.aliases or {}

    champion_version = aliases.get("champion")
    champion_metrics = None

    if champion_version is not None:
        champion_uri = f"models:/{args.model_name}/{champion_version}"

        champion_model = mlflow.sklearn.load_model(champion_uri)

        champion_metrics = evaluate_model(champion_model, X_holdout, y_holdout)

    # Apply promotion rules

    promote, reason = should_promote(
        challenger_metrics, champion_metrics, args.min_improvement, args.max_recall_drop
    )

    # Update aliases

    if promote:
        if champion_version is not None:
            set_model_alias(args.model_name, "previous_champion", champion_version)

        set_model_alias(args.model_name, "champion", args.model_version)

    # Save promotion history

    promotion_record = [
        (
            args.run_id,
            args.model_name,
            str(args.model_version),
            str(champion_version) if champion_version else None,
            float(challenger_metrics["macro_f1"]),
            float(champion_metrics["macro_f1"]) if champion_metrics else None,
            bool(promote),
            reason,
            datetime.now(UTC),
        )
    ]

    log_schema = """
        run_id STRING,
        model_name STRING,
        challenger_version STRING,
        previous_champion_version STRING,
        challenger_f1 DOUBLE,
        champion_f1 DOUBLE,
        promoted BOOLEAN,
        reason STRING,
        promotion_time TIMESTAMP
    """

    promotion_df = spark.createDataFrame(promotion_record, schema=log_schema)

    promotion_df.write.format("delta").mode("append").saveAsTable(promotion_log_table)

    # Log promotion decision in MLflow

    client.set_tag(args.run_id, "promoted", str(promote))
    client.set_tag(args.run_id, "promotion_reason", reason)

    print("Challenger Version:", args.model_version)
    print("Existing Champion:", champion_version)
    print("Promoted:", promote)
    print("Reason:", reason)


# workflow Diagram:


#     Task 3 Quality Gate Passed
#            ↓
# Read Holdout Dataset
#            ↓
# Load Challenger Model
#            ↓
# Existing Champion available?
#        /           \
#       No            Yes
#       ↓              ↓
#    Promote       Compare Both
#                      ↓
#               should_promote()
#                      ↓
#               Update Aliases
#                      ↓
#             Save Promotion History
