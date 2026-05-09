"""Pydantic request and response schemas."""

from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field


class PassengerInput(BaseModel):
    # Raw input schema for a single passenger
    PassengerId: int = Field(..., description="Passenger identifier")
    Pclass: int = Field(..., description="Ticket class")
    Name: str = Field(..., description="Passenger name")
    Sex: str = Field(..., description="Passenger sex")
    Age: Optional[float] = Field(None, description="Passenger age")
    SibSp: int = Field(..., description="Number of siblings/spouses")
    Parch: int = Field(..., description="Number of parents/children")
    Ticket: str = Field(..., description="Ticket code")
    Fare: float = Field(..., description="Ticket fare")
    Cabin: Optional[str] = Field(None, description="Cabin number")
    Embarked: Optional[str] = Field(None, description="Embarkation port")


class PredictRequest(BaseModel):
    # Request schema for batch prediction
    passengers: List[PassengerInput]


class PredictResponse(BaseModel):
    # Response schema for prediction output
    model_version: str
    predictions: List[int]


class TrainResponse(BaseModel):
    # Response schema for training endpoint
    model_version: str
    model_path: str


class EvaluateResponse(BaseModel):
    # Response schema for evaluation endpoint
    model_version: str
    metrics: dict
    metrics_path: str
