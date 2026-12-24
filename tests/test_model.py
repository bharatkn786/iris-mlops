import pytest
from sklearn.linear_model import LogisticRegression

from iris_mlops.model import build_model


def test_build_logistic_regression():

    config = {
        "type": "logistic_regression",
        "features": ["sepal_length", "sepal_width"],
        "parameters": {},
        "scaling": True,
    }

    model = build_model(config)

    assert isinstance(model.named_steps["classifier"], LogisticRegression)


def test_invalid_model():

    config = {
        "type": "invalid_model",
        "features": ["sepal_length"],
        "parameters": {},
        "scaling": True,
    }

    with pytest.raises(ValueError):
        build_model(config)
