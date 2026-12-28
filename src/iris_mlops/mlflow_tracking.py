import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
from sklearn.metrics import ConfusionMatrixDisplay


def setup_experiment(experiment_name):
    """Create or select an MLflow experiment."""

    return mlflow.set_experiment(experiment_name)


def log_training_details(config, training_table, data_fingerprint, git_commit):
    """Log training parameters and data lineage."""

    mlflow.log_param("model_type", config["type"])
    mlflow.log_param("features", config["features"])
    mlflow.log_param("scaling", config["scaling"])
    mlflow.log_param("training_table", training_table)
    mlflow.log_param("data_fingerprint", data_fingerprint)

    mlflow.log_params(config["parameters"])

    mlflow.set_tag("git_commit", git_commit)

    mlflow.log_dict(config, "model_config.json")


def log_model_artifacts(model, X_train):
    """Log the trained model with signature and input example."""

    signature = infer_signature(X_train, model.predict(X_train))

    model_info = mlflow.sklearn.log_model(
        sk_model=model,
        artifact_path="model",
        signature=signature,
        input_example=X_train.head(3),
    )

    return model_info.model_uri


def log_evaluation_metrics(model, metrics):
    """Log model evaluation metrics and confusion matrix."""

    mlflow.log_metric("accuracy", metrics["accuracy"])
    mlflow.log_metric("macro_f1", metrics["macro_f1"])

    for species, recall in metrics["recall_per_class"].items():
        mlflow.log_metric(f"recall_{species}", float(recall))

    fig, ax = plt.subplots(figsize=(7, 5))

    ConfusionMatrixDisplay(
        confusion_matrix=metrics["confusion_matrix"], display_labels=model.classes_
    ).plot(ax=ax, cmap="Blues")

    mlflow.log_figure(fig, "confusion_matrix.png")

    plt.close(fig)
