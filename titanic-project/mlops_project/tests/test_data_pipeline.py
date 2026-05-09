"""Unit tests for data pipeline validation."""

import pandas as pd
import pytest

from src.data_pipeline import validate_schema


def test_validate_schema_missing_column():
    # Ensure schema validation fails when required columns are missing
    df = pd.DataFrame({"PassengerId": [1], "Survived": [0]})
    with pytest.raises(ValueError):
        validate_schema(df, ["PassengerId", "Survived", "Pclass"])
