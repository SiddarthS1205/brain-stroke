from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from .config import settings
from .model import MODEL_NAME, load_model, predict_with_explanations
from .schemas import HealthResponse, PredictionResponse
from .utils import read_image_from_bytes

app = FastAPI(
    title="Brain Stroke Detection API",
    version="0.1.0",
    description="FastAPI backend for MRI stroke classification with Grad-CAM explanations.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = load_model(settings.model_device)


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse(status="ok", model=MODEL_NAME)


@app.post("/predict", response_model=PredictionResponse)
async def predict(file: UploadFile = File(...)) -> PredictionResponse:
    if file.content_type not in ("image/png", "image/jpeg", "image/jpg"):
        raise HTTPException(status_code=415, detail="Please upload a PNG or JPEG image.")

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        image = read_image_from_bytes(raw_bytes)
        label, confidence, heatmap_b64 = predict_with_explanations(
            model=model, image=image, device=settings.model_device
        )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}") from exc

    message = "This is a heuristic demo. Replace weights after real training."
    return PredictionResponse(
        predicted_label=label,
        confidence=confidence,
        heatmap_base64=heatmap_b64,
        message=message,
    )
