import mlflow
import mlflow.sklearn
from mlflow import MlflowClient


def register_model(model_uri, model_name):
    """Register a trained model in Unity Catalog."""

    registered_model = mlflow.register_model(model_uri=model_uri, name=model_name)

    return registered_model.version


def set_model_alias(model_name, alias, model_version):
    """Assign an alias to a registered model version."""

    client = MlflowClient()

    client.set_registered_model_alias(
        name=model_name, alias=alias, version=model_version
    )


def load_model_by_alias(model_name, alias):
    """Load a registered model using its alias."""

    model_uri = f"models:/{model_name}@{alias}"

    return mlflow.sklearn.load_model(model_uri)
