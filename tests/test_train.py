import pandas as pd

from train import mature_validation_cuts


def test_validation_label_maturity():
    cutoff = pd.Timestamp("2025-01-25")

    validation = pd.DataFrame(
        {"label_ready": pd.to_datetime(["2025-01-24", "2025-01-25", "2025-01-26"])}
    )

    train = pd.DataFrame({"id": [1, 2]})

    cuts = [
        ("fold_3", train, validation, pd.Timestamp("2025-01-20"), cutoff),
        ("test", train, validation, cutoff, pd.Timestamp("2025-02-01")),
    ]

    result = mature_validation_cuts(cuts)

    assert len(result[0][2]) == 2
    assert (result[0][2]["label_ready"] <= cutoff).all()


def test_final_test_and_training_remain_unchanged():
    cutoff = pd.Timestamp("2025-01-25")

    train = pd.DataFrame({"id": [1, 2]})

    validation = pd.DataFrame(
        {"label_ready": pd.to_datetime(["2025-01-24", "2025-01-26"])}
    )

    cuts = [
        ("fold_3", train, validation, pd.Timestamp("2025-01-20"), cutoff),
        ("test", train, validation, cutoff, pd.Timestamp("2025-02-01")),
    ]

    result = mature_validation_cuts(cuts)

    pd.testing.assert_frame_equal(result[0][1], train)
    pd.testing.assert_frame_equal(result[1][1], train)
    pd.testing.assert_frame_equal(result[1][2], validation)
