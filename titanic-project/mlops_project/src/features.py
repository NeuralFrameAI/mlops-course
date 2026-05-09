"""Feature engineering logic for the Titanic dataset."""

from __future__ import annotations

import re
from typing import Callable

import pandas as pd


def extract_title(name: str) -> str:
    # Extract a social title from the passenger name
    match = re.search(r",\s*([^\.]+)\.", name)
    return match.group(1).strip() if match else "Unknown"


def build_basic_features(data: pd.DataFrame) -> pd.DataFrame:
    # Basic one-hot encoding of categorical features
    df_local = data.copy()
    df_local = pd.get_dummies(df_local, columns=["Sex", "Embarked"], drop_first=True)
    return df_local


def build_domain_features(data: pd.DataFrame) -> pd.DataFrame:
    # Domain-inspired features for Titanic survival
    df_local = data.copy()
    df_local["FamilySize"] = df_local["SibSp"] + df_local["Parch"] + 1
    df_local["IsAlone"] = (df_local["FamilySize"] == 1).astype(int)
    df_local["Title"] = df_local["Name"].apply(extract_title)
    df_local["Deck"] = df_local["Cabin"].str[0].fillna("U")
    df_local = df_local.drop(columns=["Name", "Ticket", "Cabin"])
    df_local = pd.get_dummies(
        df_local, columns=["Sex", "Embarked", "Title", "Deck"], drop_first=True
    )
    return df_local


def build_interaction_features(data: pd.DataFrame) -> pd.DataFrame:
    # Interaction features on top of domain features
    df_local = build_domain_features(data)
    df_local["FarePerPerson"] = df_local["Fare"] / (df_local["SibSp"] + df_local["Parch"] + 1)
    df_local["Pclass_Fare"] = df_local["Pclass"] * df_local["Fare"]
    return df_local


def get_feature_builder(strategy: str) -> Callable[[pd.DataFrame], pd.DataFrame]:
    # Map strategy names to feature builders
    if strategy == "basic":
        return build_basic_features
    if strategy == "interaction":
        return build_interaction_features
    return build_domain_features
