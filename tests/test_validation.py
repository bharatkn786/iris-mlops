from pathlib import Path

import pytest

from iris_mlops.validation import check_splits, read_iris

DATA = Path(__file__).resolve().parents[1] / "data"


def test_training_splits():
    dev, stage, prod, batch, val, holdout = [
        read_iris(DATA / f"{name}.csv")
        for name in [
            "train_dev",
            "train_stage",
            "train_prod",
            "train_prod_new_batch",
            "validation",
            "holdout",
        ]
    ]
    assert list(map(len, (dev, stage, prod, batch, val, holdout))) == [
        45,
        66,
        75,
        15,
        30,
        30,
    ]
    assert dev.items() < stage.items() < prod.items()
    assert prod.keys().isdisjoint(batch)
    check_splits(prod | batch, val, holdout)


def test_scoring():
    normal, drift = [
        read_iris(DATA / f"scoring_{name}.csv", labelled=False)
        for name in ("normal", "drifted")
    ]
    assert len(normal) == 30 and normal.keys() == drift.keys()
    for key in normal:
        assert drift[key][0] == pytest.approx([x + 1 for x in normal[key][0]])


def test_leakage():
    with pytest.raises(ValueError, match="overlap"):
        check_splits({1: None}, {2: None}, {1: None})


@pytest.mark.parametrize(
    "bad", ["1,1,1,1,1", "2,,1,1,1", "2,-1,1,1,1", "2,NaN,1,1,1", "2,0,1,1,1"]
)
def test_bad_rows(tmp_path, bad):
    path = tmp_path / "invalid.csv"
    path.write_text(
        "row_id,sepal_length,sepal_width,petal_length,petal_width\n1,1,1,1,1\n" + bad
    )
    with pytest.raises(ValueError):
        read_iris(path, labelled=False)
