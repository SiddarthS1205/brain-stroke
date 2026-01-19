# Brain Stroke Detection Web App

Full-stack, resume-ready project for MRI stroke detection with explainability.

- **Frontend:** React + Tailwind + Axios (Vite)
- **Backend:** FastAPI + Uvicorn
- **ML:** PyTorch CNN skeleton + Grad-CAM
- **Explainability:** Grad-CAM heatmap returned as base64 PNG
- **Deployment:** Vercel (frontend) + Render/Railway (backend)

## Repository layout
- `backend/` — FastAPI service and model code
- `frontend/` — React + Tailwind single-page UI

## Quickstart (local)
### 1) Backend
```bash
cd backend
python -m venv .venv
.venv\Scripts\activate  # Windows
pip install -r requirements.txt
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```
API docs: `http://localhost:8000/docs`

### 2) Frontend
```bash
cd frontend
npm install
npm run dev  # opens http://localhost:5173
```
Create a `.env` in `frontend/` with `VITE_API_BASE=http://localhost:8000`.

## Features
- Upload MRI (PNG/JPEG) → API → model → Grad-CAM heatmap overlay.
- Deterministic heuristic CNN (placeholder) so the pipeline runs without training.
- CORS preconfigured for Vite dev server.

## How to swap in a real model
1. Train a CNN (e.g., ResNet/EfficientNet) on your MRI stroke dataset.
2. Export weights (PyTorch `state_dict`).
3. Replace `StrokeHeuristicCNN` in `backend/app/model.py` with your architecture and load weights in `load_model`.
4. Keep the `/predict` contract the same so the frontend keeps working.

## Deployment guide
### Backend on Render (works similarly on Railway)
1. Push this repo to GitHub.
2. On Render: “New Web Service” → pick repo → root `/backend`.
3. Build command: `pip install -r requirements.txt`
4. Start command: `uvicorn app.main:app --host 0.0.0.0 --port $PORT`
5. Set environment:
   - `PYTHON_VERSION=3.11`
   - (optional) `MODEL_DEVICE=cpu`
6. After deploy, copy the public URL (e.g., `https://stroke-api.onrender.com`).

### Frontend on Vercel
1. New Vercel project → set root to `/frontend`.
2. Environment variable: `VITE_API_BASE=https://stroke-api.onrender.com`
3. Framework preset: Vite.
4. Deploy. Frontend will call the hosted backend.

## Suggested next steps
- Replace heuristic model with trained weights and add validation metrics.
- Persist predictions/patient metadata with Postgres/MongoDB.
- Add auth and HTTPS for PHI. Use signed URLs for uploads if storing images.
- Add CI checks (lint, type check) and unit tests for the pipeline.
