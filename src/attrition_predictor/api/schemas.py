"""Pydantic v2 request and response schemas enforcing the 30-feature IBM HR contract."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class EmployeeProfile(BaseModel):
    """Complete 30-feature employee profile matching the IBM HR schema with safe defaults."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "Age": 29,
                "BusinessTravel": "Travel_Frequently",
                "DailyRate": 650,
                "Department": "Sales",
                "DistanceFromHome": 18,
                "Education": 3,
                "EducationField": "Marketing",
                "EnvironmentSatisfaction": 1,
                "Gender": "Male",
                "HourlyRate": 55,
                "JobInvolvement": 2,
                "JobLevel": 1,
                "JobRole": "Sales Representative",
                "JobSatisfaction": 1,
                "MaritalStatus": "Single",
                "MonthlyIncome": 2650,
                "MonthlyRate": 14000,
                "NumCompaniesWorked": 3,
                "OverTime": "Yes",
                "PercentSalaryHike": 12,
                "PerformanceRating": 3,
                "RelationshipSatisfaction": 2,
                "StockOptionLevel": 0,
                "TotalWorkingYears": 4,
                "TrainingTimesLastYear": 2,
                "WorkLifeBalance": 2,
                "YearsAtCompany": 1,
                "YearsInCurrentRole": 1,
                "YearsSinceLastPromotion": 1,
                "YearsWithCurrManager": 0,
            }
        }
    )

    Age: int = Field(default=36, ge=18, le=65)
    BusinessTravel: Literal["Non-Travel", "Travel_Rarely", "Travel_Frequently"] = "Travel_Rarely"
    DailyRate: int = Field(default=802, ge=100, le=2000)
    Department: Literal["Human Resources", "Research & Development", "Sales"] = (
        "Research & Development"
    )
    DistanceFromHome: int = Field(default=7, ge=1, le=60)
    Education: int = Field(default=3, ge=1, le=5)
    EducationField: Literal[
        "Human Resources",
        "Life Sciences",
        "Marketing",
        "Medical",
        "Other",
        "Technical Degree",
    ] = "Life Sciences"
    EnvironmentSatisfaction: int = Field(default=3, ge=1, le=4)
    Gender: Literal["Female", "Male"] = "Male"
    HourlyRate: int = Field(default=66, ge=20, le=150)
    JobInvolvement: int = Field(default=3, ge=1, le=4)
    JobLevel: int = Field(default=2, ge=1, le=5)
    JobRole: Literal[
        "Healthcare Representative",
        "Human Resources",
        "Laboratory Technician",
        "Manager",
        "Manufacturing Director",
        "Research Director",
        "Research Scientist",
        "Sales Executive",
        "Sales Representative",
    ] = "Research Scientist"
    JobSatisfaction: int = Field(default=3, ge=1, le=4)
    MaritalStatus: Literal["Divorced", "Married", "Single"] = "Married"
    MonthlyIncome: int = Field(default=4919, ge=500, le=50000)
    MonthlyRate: int = Field(default=14236, ge=1000, le=40000)
    NumCompaniesWorked: int = Field(default=2, ge=0, le=15)
    OverTime: Literal["No", "Yes"] = "No"
    PercentSalaryHike: int = Field(default=14, ge=5, le=40)
    PerformanceRating: int = Field(default=3, ge=1, le=4)
    RelationshipSatisfaction: int = Field(default=3, ge=1, le=4)
    StockOptionLevel: int = Field(default=1, ge=0, le=3)
    TotalWorkingYears: int = Field(default=10, ge=0, le=50)
    TrainingTimesLastYear: int = Field(default=3, ge=0, le=10)
    WorkLifeBalance: int = Field(default=3, ge=1, le=4)
    YearsAtCompany: int = Field(default=5, ge=0, le=45)
    YearsInCurrentRole: int = Field(default=3, ge=0, le=30)
    YearsSinceLastPromotion: int = Field(default=1, ge=0, le=25)
    YearsWithCurrManager: int = Field(default=3, ge=0, le=30)


class ShapFactor(BaseModel):
    """Single SHAP explanation driver."""

    feature: str
    value: str | int | float
    shap_value: float
    direction: Literal["Risk", "Protective"]


class PredictionResponse(BaseModel):
    """Single employee attrition risk prediction with local SHAP explanation."""

    attrition_probability: float
    attrition_risk_percent: float
    risk_tier: Literal["LOW", "MODERATE", "HIGH"]
    predicted_attrition: Literal["Yes", "No"]
    operating_threshold: float
    top_factors: list[ShapFactor]


class BatchPredictionRequest(BaseModel):
    """Batch prediction payload capped at 500 records per request."""

    employees: list[EmployeeProfile] = Field(..., min_length=1, max_length=500)


class BatchPredictionItem(BaseModel):
    """Single item in batch prediction output."""

    index: int
    attrition_probability: float
    attrition_risk_percent: float
    risk_tier: Literal["LOW", "MODERATE", "HIGH"]
    predicted_attrition: Literal["Yes", "No"]


class BatchPredictionResponse(BaseModel):
    """Vectorized batch scoring response."""

    count: int
    operating_threshold: float
    predictions: list[BatchPredictionItem]
