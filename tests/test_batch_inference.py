import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest

from iris_mlops import batch_inference as batch


@pytest.fixture
def scoring_job(monkeypatch):
    """Run the wheel entry point locally with fake Spark, registry and Delta I/O."""
    spark = Mock()
    session = Mock()
    session.builder.getOrCreate.return_value = spark
    monkeypatch.setitem(
        sys.modules, "pyspark.sql", SimpleNamespace(SparkSession=session)
    )
    monkeypatch.setattr(batch.mlflow, "set_registry_uri", Mock())
    client = Mock()
    client.get_model_version_by_alias.return_value.version = "1"
    monkeypatch.setattr(batch, "MlflowClient", lambda: client)

    scoring = pd.DataFrame({"row_id": [1, 2]})
    reader = Mock()
    reader.return_value.toPandas.return_value = scoring
    monkeypatch.setattr(batch, "read_delta_table", reader)
    predictions = scoring.assign(
        predicted_species=["setosa", "virginica"],
        model_name="mlops_prod.iris_prod.iris_classifier_prod",
        model_version="1",
    )
    monkeypatch.setattr(
        batch, "generate_batch_predictions", Mock(return_value=predictions)
    )
    writer = Mock()
    monkeypatch.setattr(batch, "write_delta_table", writer)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_batch_inference",
            "--catalog",
            "mlops_prod",
            "--schema",
            "iris_prod",
            "--suffix",
            "prod",
            "--test-profile",
            "production",
            "--expected-scoring-rows",
            "2",
        ],
    )
    return predictions, spark, writer


@pytest.mark.parametrize(
    ("column", "value", "error"),
    [
        ("predicted_species", "unknown", "Invalid or missing predictions"),
        ("predicted_species", None, "Invalid or missing predictions"),
        ("row_id", 99, "row IDs"),
        ("model_version", "2", "incorrect model version"),
        ("model_name", "other", "unexpected model"),
    ],
)
def test_invalid_batch_never_overwrites_table(scoring_job, column, value, error):
    predictions, _, writer = scoring_job
    predictions.loc[0, column] = value

    with pytest.raises(ValueError, match=error):
        batch.run_batch_inference()

    writer.assert_not_called()


def test_wrong_batch_size_blocks_write(scoring_job, monkeypatch):
    _, _, writer = scoring_job
    monkeypatch.setattr(sys, "argv", [*sys.argv[:-1], "30"])
    with pytest.raises(ValueError, match="Unexpected scoring batch size"):
        batch.run_batch_inference()
    writer.assert_not_called()


def test_valid_batch_writes_once(scoring_job):
    predictions, spark, writer = scoring_job
    batch.run_batch_inference()
    spark.createDataFrame.assert_called_once_with(predictions)
    writer.assert_called_once_with(
        spark.createDataFrame.return_value, "mlops_prod.iris_prod.iris_predictions_prod"
    )
