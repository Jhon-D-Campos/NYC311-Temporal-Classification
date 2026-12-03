import pytest

from src.evaluation import confusion_table, metrics


def test_perfect_predictions():
    y = [0, 0, 1, 1]
    p = [0, 0, 1, 1]

    result = metrics(y, p)

    assert result["accuracy"] == 1.0
    assert result["precision"] == 1.0
    assert result["recall"] == 1.0
    assert result["f1"] == 1.0
    assert result["balanced_accuracy"] == 1.0


def test_incorrect_predictions():
    y = [0, 0, 1, 1]
    p = [1, 1, 0, 0]

    result = metrics(y, p)

    assert result["accuracy"] == 0.0
    assert result["precision"] == 0.0
    assert result["recall"] == 0.0
    assert result["f1"] == 0.0
    assert result["balanced_accuracy"] == 0.0


def test_partial_predictions():
    y = [0, 0, 1, 1]
    p = [0, 1, 1, 1]

    result = metrics(y, p)

    assert result["accuracy"] == pytest.approx(0.75)
    assert result["precision"] == pytest.approx(2 / 3)
    assert result["recall"] == 1.0
    assert result["f1"] == pytest.approx(0.8)
    assert result["balanced_accuracy"] == pytest.approx(0.75)


def test_no_positive_predictions():
    y = [0, 0, 1, 1]
    p = [0, 0, 0, 0]

    result = metrics(y, p)

    assert result["accuracy"] == 0.5
    assert result["precision"] == 0.0
    assert result["recall"] == 0.0
    assert result["f1"] == 0.0
    assert result["balanced_accuracy"] == 0.5


def test_metric_keys():
    result = metrics([0, 1], [0, 1])

    assert set(result.keys()) == {
        "accuracy",
        "precision",
        "recall",
        "f1",
        "balanced_accuracy",
    }


def test_confusion_perfect():
    y = [0, 0, 1, 1]
    p = [0, 0, 1, 1]

    result = confusion_table(y, p)

    assert result.values.tolist() == [[2, 0], [0, 2]]


def test_confusion_incorrect():
    y = [0, 0, 1, 1]
    p = [1, 1, 0, 0]

    result = confusion_table(y, p)

    assert result.values.tolist() == [[0, 2], [2, 0]]


def test_confusion_partial():
    y = [0, 0, 1, 1]
    p = [0, 1, 1, 1]

    result = confusion_table(y, p)

    assert result.values.tolist() == [[1, 1], [0, 2]]


def test_confusion_labels():
    result = confusion_table([0, 1], [0, 1])

    assert list(result.index) == ["real_0", "real_1"]
    assert list(result.columns) == ["pred_0", "pred_1"]
    assert result.shape == (2, 2)


def test_confusion_single_class():
    y = [0, 0, 0]
    p = [0, 0, 0]

    result = confusion_table(y, p)

    assert result.shape == (2, 2)
    assert result.values.tolist() == [[3, 0], [0, 0]]


def test_confusion_total():
    y = [0, 0, 1, 1, 1]
    p = [0, 1, 0, 1, 1]

    result = confusion_table(y, p)

    assert result.values.sum() == len(y)
