"""Validate Iris records before any model training."""

import csv
from math import isfinite

FEATURES = ("sepal_length", "sepal_width", "petal_length", "petal_width")
SPECIES = {"setosa", "versicolor", "virginica"}


def read_iris(path, *, labelled=True):
    required = {"row_id", *FEATURES}
    if labelled:
        required.add("species")
    rows = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if sorted(reader.fieldnames or []) != sorted(required):
            raise ValueError(f"{path.name}: invalid columns")
        for line, row in enumerate(reader, 2):
            if None in row or not all(row.values()):
                raise ValueError(f"{path.name}:{line}: missing or extra field")
            key = int(row["row_id"])
            if key in rows:
                raise ValueError(f"{path.name}:{line}: duplicate row_id {key}")
            values = tuple(float(row[f]) for f in FEATURES)
            if not all(isfinite(v) and v > 0 for v in values):
                raise ValueError(f"{path.name}:{line}: invalid measurement")
            rows[key] = (values, row.get("species"))
    if not rows or (labelled and {y for _, y in rows.values()} != SPECIES):
        raise ValueError(f"{path.name}: empty or incorrect species set")
    return rows


def check_splits(train, validation, holdout):
    if (
        train.keys() & validation.keys()
        or train.keys() & holdout.keys()
        or validation.keys() & holdout.keys()
    ):
        raise ValueError("row_id overlap across training, validation and holdout")
