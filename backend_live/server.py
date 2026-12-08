"""API that connects the React front end to the team's ML + LLM pipeline.

TEST COPY of backend/server.py using the retrained v2 model (final_model_v2/), the v2
feature pipeline (backend_live/preprocessing_v2.py) and a two-step Gemma answer (understand
the question, then answer it). The original backend is untouched.
Run from the repo root:
    python -m uvicorn backend_live.server:app --reload --port 8000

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
sys.path.insert(0, str(Path(__file__).resolve().parent))

from preprocessing_v2 import predict_proba, video_features  # noqa: E402  (v2 pipeline)
from retriever import find_info  # noqa: E402  (team's campus info lookup)

MODEL_PATH = ROOT / "final_model_v2" / "asl_extratrees_v2.joblib"
LANDMARKER_PATH = ROOT / "models" / "hand_landmarker.task"
PROMPTS_DIR = ROOT / "ollamabs" / "prompts"

MIN_CONFIDENCE = 0.60  # v2 confidence is calibrated: on new signers 0.6 accepted 72% of signs,
                       # 93% of them right (on the team's own signing: 96% accepted, 97% right)
RESPOND_MIN = 0.35     # lowest confidence /api/respond accepts per sign (a sign with a second
                       # guess counts both guesses together)
LLM_MODEL = "gemma4:e2b"

# (The FLIP_FRAMES test is gone: the v2 model averages each clip with its mirror image,
# so whether the webcam mirrors the picture no longer matters.)

bundle = joblib.load(MODEL_PATH)
CLASSES = bundle["classes"]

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
        "models": ["Extra Trees (v2)"],
        "signs": CLASSES,
        "min_confidence": MIN_CONFIDENCE,
    }


@app.post("/api/predict")
async def predict(video: UploadFile = File(...)):
    suffix = Path(video.filename or "clip.webm").suffix or ".webm"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(await video.read())
        clip_path = Path(tmp.name)

    try:
        info = video_features(clip_path, LANDMARKER_PATH)
        if info is None:
            return {"hands_detected": 0, "sign": None, "confidence": 0, "top3": []}
        probs = predict_proba(bundle, info)
    except (RuntimeError, ValueError) as err:
        raise HTTPException(status_code=422, detail=str(err))
    except Exception as err:  # show the real cause in the UI instead of a blank 500
        raise HTTPException(status_code=500, detail=f"{type(err).__name__}: {err}")
    finally:
        clip_path.unlink(missing_ok=True)

    ranked = sorted(zip(CLASSES, probs), key=lambda p: p[1], reverse=True)
    top3 = [{"sign": str(s), "confidence": round(float(p), 4)} for s, p in ranked[:3]]

    return {
        "hands_detected": info["hands_detected"],
        "frames": info["frames"],
        "sign": top3[0]["sign"],
        "confidence": top3[0]["confidence"],
        "accepted": top3[0]["confidence"] >= MIN_CONFIDENCE,
        "top3": top3,
    }


class RespondRequest(BaseModel):
    signs: list[tuple[str, float]]  # [[word, confidence 0 to 1], ...]
    # Optional: the model's second guess for each sign, same order as signs ([word, conf] or null)
    alternatives: list[tuple[str, float] | None] = []


# ---------------------------------------------------------------- step 1: understand
# Gemma first turns the signed words (plus any second guesses) into one plain English
# question. Step 2 then answers that question with the campus info.
UNDERSTAND_INSTRUCTIONS = (
    "Students sign in ASL, so you get a few key words in signing order with no grammar. "
    "Some signs may have been misread: for those you get two options. Choose one option "
    "for each position so the words make the most sense together as a question a "
    "university student would ask, then write that question in plain English. "
    'Reply only with JSON like {"words": ["...", "..."], "question": "..."}.'
)
UNDERSTAND_EXAMPLES = [
    {"role": "user", "content": "Signed words, in order:\n1. book\n2. orientation OR order\n3. how"},
    {"role": "assistant", "content": '{"words": ["book", "order", "how"], "question": "How do I order my books?"}'},
    {"role": "user", "content": "Signed words, in order:\n1. meal\n2. plan\n3. change"},
    {"role": "assistant", "content": '{"words": ["meal", "plan", "change"], "question": "How do I change my meal plan?"}'},
]


def ollama_chat(messages, **kwargs):
    try:
        from ollama import chat

        return chat(model=LLM_MODEL, messages=messages, think=False, **kwargs)["message"]["content"]
    except Exception as err:  # Ollama not running, model not pulled, etc.
        raise HTTPException(
            status_code=503,
            detail=f"Could not reach Ollama ({err}). Open Ollama and run: ollama pull {LLM_MODEL}",
        )


def understand(options):
    """options: one list per signed position, e.g. [["how"], ["change", "how"], ["major"]].
    Returns (chosen words, plain English question or None)."""
    lines = "\n".join(f"{i}. {' OR '.join(opts)}" for i, opts in enumerate(options, 1))
    reply = ollama_chat(
        [{"role": "system", "content": UNDERSTAND_INSTRUCTIONS}, *UNDERSTAND_EXAMPLES,
         {"role": "user", "content": f"Signed words, in order:\n{lines}"}],
        format="json",
        options={"temperature": 0, "num_predict": 80},
    )
    fallback = [opts[0] for opts in options]
    try:
        data = json.loads(reply)
        words = [str(w).lower().strip() for w in data.get("words", [])]
        question = str(data.get("question", "")).strip() or None
    except (ValueError, AttributeError):
        return fallback, None
    # Only accept words that were actually among the options for that position
    if len(words) != len(options) or any(w not in opts for w, opts in zip(words, options)):
        return fallback, question
    return words, question


# Added to the answer step's instructions (test backend only; prompts/instructions.txt is shared)
ANSWER_EXTRA = (
    "\nAnswer only the question the student is asking. Do not add other facts from the "
    "campus info that the question did not ask about."
)


@app.post("/api/respond")
def respond(req: RespondRequest):
    """Two Gemma calls: (1) work out the intended question, (2) answer it."""
    if not req.signs:
        raise HTTPException(status_code=400, detail="No signs given.")
    # A sign with a second guess counts both guesses together (it is "one of these two")
    alt_conf = [a[1] if a else 0.0 for a in req.alternatives] + [0.0] * len(req.signs)
    if any(conf + alt_conf[i] < RESPOND_MIN for i, (_, conf) in enumerate(req.signs)):
        return {"answer": "Sorry, I didn't catch that. Please sign again."}

    signed = [w.lower() for w, _ in req.signs]
    options = [[w] for w in signed]
    for i, alt in enumerate(req.alternatives[: len(signed)]):
        if alt and alt[0].lower() != signed[i]:
            options[i].append(alt[0].lower())

    # Step 1: pick the words and write the question
    words, question = understand(options)

    # Step 2: answer it, using campus info for the chosen words only
    info = find_info(words) or "No information available for this question."
    now = datetime.now().strftime("%A, %B %d, %Y, %I:%M %p")
    prompt = f"Current time: {now}\n\nCampus info:\n{info}\n\nStudent signed: {' '.join(words)}"
    if question:
        prompt += f"\nThe student is asking: {question}"
    answer = ollama_chat(
        [{"role": "system", "content": INSTRUCTIONS + ANSWER_EXTRA}, *EXAMPLES, {"role": "user", "content": prompt}],
        options={"temperature": 0.2, "num_predict": 150},
    )
    return {"answer": answer, "words": words, "question": question, "signed": signed}
