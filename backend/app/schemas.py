from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: str
    model: str


class PredictionResponse(BaseModel):
    predicted_label: str
    confidence: float
    heatmap_base64: str
    message: str | None = None
