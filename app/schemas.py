"""Validated request/response contracts for the ChurnGuard API."""
from pydantic import BaseModel, ConfigDict, Field


class CustomerInput(BaseModel):
    model_config = ConfigDict(extra="ignore")

    customerID: str | None = None
    gender: str
    SeniorCitizen: int = Field(ge=0, le=1)
    Partner: str
    Dependents: str
    tenure: int = Field(ge=0, le=100)
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float = Field(ge=0)

    def feature_dict(self) -> dict:
        return self.model_dump(exclude={"customerID"})


class Driver(BaseModel):
    feature: str
    contribution: float
    direction: str
    explanation: str


class PredictionResponse(BaseModel):
    churn_probability: float
    predicted_label: str
    risk_level: str
    threshold: float
    selected_model: str
    top_drivers: list[Driver]
    request_id: str
