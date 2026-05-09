"""Unit tests for feature engineering."""

import pandas as pd

from src.features import build_domain_features


def test_build_domain_features_adds_columns():
    # Validate that domain features are created as expected
    df = pd.DataFrame(
        {
            "PassengerId": [1],
            "Survived": [0],
            "Pclass": [3],
            "Name": ["Braund, Mr. Owen Harris"],
            "Sex": ["male"],
            "Age": [22.0],
            "SibSp": [1],
            "Parch": [0],
            "Ticket": ["A/5 21171"],
            "Fare": [7.25],
            "Cabin": ["C85"],
            "Embarked": ["S"],
        }
    )

    featured = build_domain_features(df)

    assert "FamilySize" in featured.columns
    assert "IsAlone" in featured.columns
    assert any(col.startswith("Title_") for col in featured.columns)
    assert any(col.startswith("Deck_") for col in featured.columns)
