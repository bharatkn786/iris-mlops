from pathlib import Path

import pandas as pd

from iris_mlops.evaluate import check_quality_gates, evaluate_model
from iris_mlops.model import build_model, load_config
from iris_mlops.promotion import should_promote
from iris_mlops.validation import FEATURES, check_splits, read_iris


def prepare_data(data):

    X = pd.DataFrame([values for values, label in data.values()], columns=FEATURES)

    y = pd.Series([label for values, label in data.values()])

    return X, y


def train_model(X_train, y_train, config):

    model = build_model(config)

    model.fit(X_train, y_train)

    return model


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]

    # 1. Load model configuration
    config = load_config(root / "config/model.yml")

    # 2. Load and validate datasets
    train_data = read_iris(root / "data/train_dev.csv")
    validation_data = read_iris(root / "data/validation.csv")
    holdout_data = read_iris(root / "data/holdout.csv")

    # 3. Check data leakage
    check_splits(train_data, validation_data, holdout_data)

    print("\n--- Data Validation ---")
    print("Data validation passed!")
    print("No data leakage detected!")
    print("Training records:", len(train_data))
    print("Validation records:", len(validation_data))
    print("Holdout records:", len(holdout_data))

    # 4. Prepare features and target
    X_train, y_train = prepare_data(train_data)
    X_val, y_val = prepare_data(validation_data)

    # 5. Train model
    model = train_model(X_train, y_train, config)

    print("\n--- Model Training ---")
    print("Model trained successfully!")
    print("Model Type:", config["type"])
    print("Selected Features:", config["features"])
    print("Training Shape:", X_train.shape)
    print(model)

    # 6. Evaluate model
    metrics = evaluate_model(model, X_val, y_val)

    print("\n--- Validation Metrics ---")
    print("Accuracy:", metrics["accuracy"])
    print("Macro F1:", metrics["macro_f1"])
    print("Recall:", metrics["recall_per_class"])
    print("Confusion Matrix:")
    print(metrics["confusion_matrix"])

    # 7. Check quality gates
    passed = check_quality_gates(metrics, min_accuracy=0.70, min_recall=0.50)

    print("\n--- Quality Gates ---")
    print("Quality Gate Passed:", passed)

    if not passed:
        raise ValueError("Model failed quality gates")

    print("\nModel is eligible for registration!")

    # 8. Evaluate challenger on holdout data
    X_holdout, y_holdout = prepare_data(holdout_data)

    challenger_metrics = evaluate_model(model, X_holdout, y_holdout)

    print("\n--- Holdout Metrics ---")
    print("Macro F1:", challenger_metrics["macro_f1"])
    print("Recall:", challenger_metrics["recall_per_class"])

    # 9. Simulate first deployment
    champion_metrics = None

    promote, reason = should_promote(challenger_metrics, champion_metrics)

    print("\n--- Promotion Decision ---")
    print("Promote:", promote)
    print("Reason:", reason)
