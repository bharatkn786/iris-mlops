from iris_mlops.evaluate import check_quality_gates


def test_quality_gate_pass():

    metrics = {
        "accuracy": 0.85,
        "recall_per_class": {"setosa": 1.0, "versicolor": 0.7, "virginica": 0.8},
    }

    assert check_quality_gates(metrics, 0.70, 0.50)


def test_low_accuracy():

    metrics = {
        "accuracy": 0.60,
        "recall_per_class": {"setosa": 0.8, "versicolor": 0.7, "virginica": 0.6},
    }

    assert not check_quality_gates(metrics, 0.70, 0.50)


def test_low_recall():

    metrics = {
        "accuracy": 0.90,
        "recall_per_class": {"setosa": 1.0, "versicolor": 0.3, "virginica": 0.9},
    }

    assert not check_quality_gates(metrics, 0.70, 0.50)
