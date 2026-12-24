from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score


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
