import pandas as pd
import pytest

from src.target import make_target


def build_data():
    return pd.DataFrame(
        {
            "unique_key": ["10", "20", "30", "40"],
            "created_date": ["2025-01-01 00:00:00"] * 4,
            "closed_date": [
                "2025-01-01 12:00:00",
                "2025-01-02 00:00:00",
                "2025-01-03 00:00:00",
                None,
            ],
        }
    )


def test_target_values():
    result = make_target(build_data(), "2025-02-01")
    assert result["P_24h"].tolist() == [1, 0, 0, 0]


def test_label_ready():
    result = make_target(build_data(), "2025-02-01")
    assert (
        result["label_ready"] - result["created_date"] == pd.Timedelta(hours=24)
    ).all()


def test_immature_labels():
    result = make_target(build_data(), "2025-01-01 12:00:00")
    assert result.empty


def test_duplicate_ids():
    df = build_data()
    df.loc[1, "unique_key"] = "10"

    with pytest.raises(ValueError):
        make_target(df, "2025-02-01")


def test_invalid_closed_date():
    df = build_data()
    df.loc[0, "closed_date"] = "2024-12-31 00:00:00"

    result = make_target(df, "2025-02-01")
    assert "10" not in result["unique_key"].tolist()


def test_observation_required():
    with pytest.raises(ValueError):
        make_target(build_data())
