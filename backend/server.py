"""API that connects the React front end to the team's ML + LLM pipeline.

Run from the repo root:
    pip install -r backend/requirements.txt
    uvicorn backend.server:app --reload --port 8000

Endpoints
    GET  /api/health    model status and available signs
    POST /api/predict   webcam clip (video file) -> predicted sign, confidence, top 3
    POST /api/respond   list of [word, confidence] -> answer from the Ollama LLM
"""
import json
import sys
import tempfile
from datetime import datetime
from pathlib import Path

import joblib
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ollamabs"))

from preprocessing import clip_to_row, extract  # noqa: E402  (team's pipeline)
from retriever import find_info  # noqa: E402  (team's campus info lookup)

MODEL_PATH = ROOT / "final_baseline_model" / "asl_random_forest.joblib"
LANDMARKER_PATH = ROOT / "models" / "hand_landmarker.task"
PROMPTS_DIR = ROOT / "ollamabs" / "prompts"

MIN_CONFIDENCE = 0.70  # same threshold as demo.ipynb (0 to 1 scale)
LLM_MODEL = "gemma4:e2b"

bundle = joblib.load(MODEL_PATH)
model = bundle["model"]
feature_columns = bundle["feature_columns"]

INSTRUCTIONS = (PROMPTS_DIR / "instructions.txt").read_text(encoding="utf-8")
EXAMPLES = json.loads((PROMPTS_DIR / "examples.json").read_text(encoding="utf-8"))

app = FastAPI(title="ASL 410 API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "models": ["Random Forest"],
        "signs": [str(c) for c in model.classes_],
        "min_confidence": MIN_CONFIDENCE,
    }


@app.post("/api/predict")
async def predict(video: UploadFile = File(...)):
    suffix = Path(video.filename or "clip.webm").suffix or ".webm"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(await video.read())
        clip_path = Path(tmp.name)

    try:
        landmarks = extract(clip_path, LANDMARKER_PATH)
        if landmarks.empty:
            return {"hands_detected": 0, "sign": None, "confidence": 0, "top3": []}
        row = clip_to_row(landmarks)[feature_columns]
    except (RuntimeError, ValueError) as err:
        raise HTTPException(status_code=422, detail=str(err))
    except Exception as err:  # show the real cause in the UI instead of a blank 500
        raise HTTPException(status_code=500, detail=f"{type(err).__name__}: {err}")
    finally:
        clip_path.unlink(missing_ok=True)

    probs = model.predict_proba(row)[0]
    ranked = sorted(zip(model.classes_, probs), key=lambda p: p[1], reverse=True)
    top3 = [{"sign": str(s), "confidence": round(float(p), 4)} for s, p in ranked[:3]]

    return {
        "hands_detected": int(landmarks["hand"].nunique()),
        "frames": int(landmarks["frame"].nunique()),
        "sign": top3[0]["sign"],
        "confidence": top3[0]["confidence"],
        "accepted": top3[0]["confidence"] >= MIN_CONFIDENCE,
        "top3": top3,
    }


class RespondRequest(BaseModel):
    signs: list[tuple[str, float]]  # [[word, confidence 0 to 1], ...]


@app.post("/api/respond")
def respond(req: RespondRequest):
    """Same logic as respond() in demo.ipynb / ollamabs/main.py."""
    if not req.signs:
        raise HTTPException(status_code=400, detail="No signs given.")
    if any(conf < MIN_CONFIDENCE for _, conf in req.signs):
        return {"answer": "Sorry, I didn't catch that. Please sign again."}

    words = [w.lower() for w, _ in req.signs]
    info = find_info(words) or "No information available for this question."
    now = datetime.now().strftime("%A, %B %d, %Y, %I:%M %p")
    prompt = f"Current time: {now}\n\nCampus info:\n{info}\n\nStudent signed: {' '.join(words)}"

    try:
        from ollama import chat

        reply = chat(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": INSTRUCTIONS},
                *EXAMPLES,
                {"role": "user", "content": prompt},
            ],
            think=False,
            options={"temperature": 0.2, "num_predict": 150},
        )
    except Exception as err:  # Ollama not running, model not pulled, etc.
        raise HTTPException(
            status_code=503,
            detail=f"Could not reach Ollama ({err}). Open Ollama and run: ollama pull {LLM_MODEL}",
        )

    return {"answer": reply["message"]["content"], "words": words}
