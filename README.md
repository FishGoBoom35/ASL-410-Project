# ASL Campus Assistant (CSC 410 AI Project)

A webcam app that recognizes American Sign Language (ASL) signs and uses them to answer questions about the University of Tampa.

**Team:** Cian, Connor, Sean, Kevin, Joey

## What it does

The user signs a short question one word at a time, such as **HOW ORDER BOOK**. For each sign, the app:

1. Records a short clip from the webcam.
2. Tracks the hands with MediaPipe Hand Landmarker (pretrained).
3. Converts the hand movement into 520 features.
4. Predicts the word with our trained Random Forest model.

Once the question is signed, the words go to a local language model (Gemma, run through Ollama). It answers using campus information stored in the project.

**Supported signs:** book, change, how, key, long, major, meal, order, orientation, plan, room

## Requirements

- Python, with the packages in `backend/requirements.txt`
- Node.js
- Ollama, with the model pulled: `ollama pull gemma4:e2b`
- A webcam

The trained model (`final_baseline_model/asl_random_forest.joblib`) and the MediaPipe model (`models/hand_landmarker.task`) are both in the repo.

## Setup and run

**Backend** (from the repo root):

```bash
pip install -r backend/requirements.txt
uvicorn backend.server:app --reload --port 8000
```

**Front end** (in a second terminal):

```bash
cd asl-frontend/frontend
npm install
npm run dev
```

Open http://localhost:5173 and make sure Ollama is running.

**Notebook demo (no webcam):** open `demo.ipynb` and run all cells.

## How to use it

1. Click **Start Camera**.
2. Click **Record Sign** and do one sign.
3. Repeat for each word.
4. Click **Ask** to get an answer.

## Output

- **Predicted sign** and a **confidence** score from 0 to 1. This is the share of the model's vote that went to that word.
- Only signs with a confidence of 0.70 or higher are accepted.
- The LLM gives a short answer based on the campus information.

## Results

Over 30 test splits, the Random Forest averaged **87% accuracy**. It was chosen over Logistic Regression (70%) and XGBoost (87%).

## Limitations

- Only recognizes 11 signs, one sign per clip.
- Trained on 450 clips from 4 signers.
- Campus information currently covers books and majors.

## Repository

- `backend/`: API connecting the front end, model, and LLM
- `asl-frontend/`: web app
- `preprocessing.py`: hand tracking and feature extraction
- `baseline_models.ipynb`: model training and evaluation
- `demo.ipynb`: end to end demo
- `ollamabs/`: LLM and campus information
- `report/`: final report (PDF)
- `slides/`: final presentation
