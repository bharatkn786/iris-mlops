from iris_mlops.promotion import should_promote

champion = {
    "macro_f1": 0.85,
    "recall_per_class": {"setosa": 1.0, "versicolor": 0.8, "virginica": 0.8},
}


def test_first_promotion():

    promote, _ = should_promote(champion, None)

    assert promote


def test_better_challenger():

    challenger = {
        "macro_f1": 0.93,
        "recall_per_class": {"setosa": 1.0, "versicolor": 0.9, "virginica": 0.9},
    }

    promote, _ = should_promote(challenger, champion)

    assert promote


def test_tie():

    promote, _ = should_promote(champion, champion)

    assert not promote


def test_recall_drop():

    challenger = {
        "macro_f1": 0.90,
        "recall_per_class": {"setosa": 1.0, "versicolor": 0.6, "virginica": 1.0},
    }

    promote, _ = should_promote(challenger, champion)

    assert not promote
