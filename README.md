# ASL-410-Project

Demo is in the demo.ipynb file

## Running the web app (front end + model + LLM)

You need two terminals, both started from the repo root.

**1. Backend (Python)**

```bash
pip install -r backend/requirements.txt
uvicorn backend.server:app --reload --port 8000
```

For the LLM answers, Ollama also has to be open with the model pulled (`ollama pull gemma4:e2b`). See `ollamabs/SetupGuide.txt`.

**2. Front end (React)**

```bash
cd asl-frontend/frontend
npm install
npm run dev
```

Open http://localhost:5173, click Start Camera, then Record Sign for each word. Each sign recorded with at least 70% confidence is added to the sentence. Click Ask to get an answer from the LLM.

How it fits together: the browser records a 2.5 second clip, `backend/server.py` runs it through `preprocessing.py` (MediaPipe landmarks to 520 features) and the saved Random Forest, then `/api/respond` sends the words through `ollamabs/retriever.py` and Ollama, the same as in `demo.ipynb`.
