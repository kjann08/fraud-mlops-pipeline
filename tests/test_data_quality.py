import pytest

from src.data import DataQualityError, generate, validate


def test_generated_data_passes(small_df):
    report = validate(small_df)
    assert report["checks_passed"] is True
    assert report["rows"] == len(small_df)
    assert 0.0 < report["fraud_rate"] < 0.2


def test_missing_column_is_rejected(small_df):
    with pytest.raises(DataQualityError, match="Missing columns"):
        validate(small_df.drop(columns=["amount"]))


def test_null_values_are_rejected(small_df):
    bad = small_df.copy()
    bad.loc[0, "amount"] = None
    with pytest.raises(DataQualityError, match="missing values"):
        validate(bad)


def test_negative_amount_is_rejected(small_df):
    bad = small_df.copy()
    bad.loc[0, "amount"] = -5
    with pytest.raises(DataQualityError, match="amount"):
        validate(bad)


def test_bad_hour_is_rejected(small_df):
    bad = small_df.copy()
    bad.loc[0, "hour"] = 30
    with pytest.raises(DataQualityError, match="hour"):
        validate(bad)


def test_generation_is_reproducible():
    assert generate(500, seed=7).equals(generate(500, seed=7))
