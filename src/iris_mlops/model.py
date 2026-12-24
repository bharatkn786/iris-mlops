import yaml
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


def load_config(path):
    with open(path, "r") as file:
        return yaml.safe_load(file)["model"]


def build_model(config):

    models = {
        "logistic_regression": LogisticRegression,
        "svm": SVC,
        "knn": KNeighborsClassifier,
        "decision_tree": DecisionTreeClassifier,
    }

    model_type = config["type"]
    features = config["features"]
    parameters = config["parameters"]

    if model_type not in models:
        raise ValueError(f"Unsupported model: {model_type}")

    classifier = models[model_type](**parameters)

    transformer = ColumnTransformer(
        transformers=[
            (
                "features",
                StandardScaler() if config["scaling"] else "passthrough",
                features,
            )
        ]
    )

    pipeline = Pipeline([("preprocessing", transformer), ("classifier", classifier)])

    return pipeline
