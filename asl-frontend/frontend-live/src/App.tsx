import { useEffect, useRef, useState } from "react";


type Question = {
  question: string;
  words: string[];
};

const vocabulary = [
  "BOOK",
  "CHANGE",
  "HOW",
  "KEY",
  "LONG",
  "MAJOR",
  "MEAL",
  "ORDER",
  "ORIENTATION",
  "PLAN",
  "ROOM",
];

const questions: Question[] = [
  { question: "How do I change my major?", words: ["HOW", "CHANGE", "MAJOR"] },
  {
    question: "How do I order a meal plan?",
    words: ["HOW", "ORDER", "MEAL", "PLAN"],
  },
  {
    question: "How do I change my meal plan?",
    words: ["HOW", "CHANGE", "MEAL", "PLAN"],
  },
  { question: "How long is orientation?", words: ["HOW", "LONG", "ORIENTATION"] },
  { question: "How do I book a room?", words: ["HOW", "BOOK", "ROOM"] },
  { question: "How do I get my room key?", words: ["HOW", "ROOM", "KEY"] },
  { question: "How do I change my room?", words: ["HOW", "CHANGE", "ROOM"] },
  { question: "What is the orientation plan?", words: ["ORIENTATION", "PLAN"] },
];


function Header() {
  return (
    <header className="site-header">
      <img
        className="ut-wordmark"
        src="/assets/f67a7.png"
        width="219"
        height="78"
        alt="The University of Tampa"
      />

      <div className="app-title">
        <strong>ASL Sign Recognition</strong>
        <span>A UNIVERSITY OF TAMPA STUDENT PROJECT</span>
      </div>

      <div className="seal-slot">
        <img
          src="/assets/75cc2.png"
          width="78"
          height="78"
          alt="University of Tampa Spartans seal"
        />
      </div>
    </header>
  );
}

function EditorialIntro() {
  return (
    <section className="intro">
      <div>
        <p className="eyebrow bold-face">COMMUNICATION WITHOUT LIMITS</p>
        <h1 className="bold-face">Your signs. Understood.</h1>
      </div>

      <div className="intro-context">
        <p>Real-time ASL, built by UTampa students.</p>

        <div className="facts bold-face">
          <span>11 SIGNS</span>
          <span>/&nbsp; RANDOM FOREST</span>
          <span>/&nbsp; LLM ANSWERS</span>
        </div>
      </div>
    </section>
  );
}

// ------------------------------------------------------------------ API
// Talks to backend/server.py (FastAPI). Vite proxies /api to localhost:8000.

const CLIP_MS = 2500; // length of one recorded sign

type Guess = { sign: string; confidence: number };

type Prediction = {
  hands_detected: number;
  sign: string | null;
  confidence: number;
  accepted?: boolean;
  top3: Guess[];
};

// alt: the model's second guess, sent to the AI so it can pick the word that makes sense
type Sign = { word: string; confidence: number; alt?: Guess };

// A sign is added when the top guess reaches the cutoff (0.6 from the backend), or when the
// top two guesses together reach it; then both go to the AI to pick from.
// When the top guess alone is enough, a second guess at least this likely is still kept.
const ALT_MIN = 0.15;

type AppState = "idle" | "ready" | "recording" | "predicting" | "high" | "low" | "nohands";

async function readJson(res: Response, fallback: string) {
  const text = await res.text();
  if (!text) {
    throw new Error(
      "No reply from the Python server. Check that uvicorn is running in your other terminal, and look there for an error.",
    );
  }
  let body;
  try {
    body = JSON.parse(text);
  } catch {
    throw new Error(`${fallback}: ${text.slice(0, 200)}`);
  }
  if (!res.ok) throw new Error(body.detail ?? fallback);
  return body;
}

async function apiPredict(clip: Blob): Promise<Prediction> {
  const form = new FormData();
  form.append("video", clip, "clip.webm");
  const res = await fetch("/api/predict", { method: "POST", body: form });
  return readJson(res, "Prediction failed");
}

async function apiRespond(signs: Sign[]): Promise<{ answer: string; question?: string | null }> {
  const res = await fetch("/api/respond", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      signs: signs.map((s) => [s.word.toLowerCase(), s.confidence]),
      alternatives: signs.map((s) => (s.alt ? [s.alt.sign.toLowerCase(), s.alt.confidence] : null)),
    }),
  });
  const body = await readJson(res, "LLM request failed");
  return { answer: body.answer, question: body.question };
}

const pct = (n: number) => Math.round(n * 100);

// ------------------------------------------------------------ components

function StatusChip({ children }: { children: React.ReactNode }) {
  return <span className="status-chip">{children}</span>;
}

function CameraFeed({
  state,
  videoRef,
  hands,
}: {
  state: AppState;
  videoRef: React.RefObject<HTMLVideoElement | null>;
  hands: number | null;
}) {
  return (
    <div className="camera-feed">
      <video ref={videoRef} className="webcam-video" autoPlay playsInline muted />

      <span className="feed-label">Webcam Feed</span>

      <div className="detection-chips">
        <StatusChip>Hands detected: {hands ?? "—"}</StatusChip>
        {state === "recording" && <StatusChip>● REC</StatusChip>}
        {state === "predicting" && <StatusChip>Analyzing…</StatusChip>}
      </div>

      {state === "idle" && (
        <div className="camera-message">
          <strong className="bold-face">Click Start Camera to begin</strong>
          <span>Allow webcam access when prompted.</span>
        </div>
      )}

      {state === "nohands" && (
        <div className="camera-message warning">
          <strong className="bold-face">No hands detected</strong>
          <span>Bring your hands into the camera frame and sign again.</span>
        </div>
      )}

      <span className="tracking-label">
        Tracking: MediaPipe Hand Landmarker
      </span>
    </div>
  );
}

function CameraPanel({
  state,
  videoRef,
  hands,
  onStart,
  onRecord,
  onReset,
}: {
  state: AppState;
  videoRef: React.RefObject<HTMLVideoElement | null>;
  hands: number | null;
  onStart: () => void;
  onRecord: () => void;
  onReset: () => void;
}) {
  const guidance = {
    idle: "Ready when you are.",
    ready: "Press Record Sign, then sign one word.",
    recording: "Signing… hold it for a couple of seconds.",
    predicting: "Reading your sign…",
    high: "Got it. Record the next sign or ask your question.",
    low: "Not sure about that one. Try that sign again.",
    nohands: "Keep your hands visible",
  }[state];

  const busy = state === "recording" || state === "predicting";

  return (
    <section className="panel camera-panel">
      <div className="panel-heading">
        <h2 className="bold-face">Live camera</h2>

        <StatusChip>
          {state === "idle" ? "CAMERA OFF" : "●  LIVE"}
        </StatusChip>
      </div>

      <CameraFeed state={state} videoRef={videoRef} hands={hands} />

      <div className="camera-controls">
        {state === "idle" ? (
          <button className="primary-button bold-face" onClick={onStart}>
            Start Camera&nbsp; →
          </button>
        ) : (
          <button
            className="primary-button bold-face"
            onClick={onRecord}
            disabled={busy}
          >
            {state === "recording" ? "Recording…" : "Record Sign"}
          </button>
        )}

        <button className="secondary-button bold-face" onClick={onReset}>
          Reset
        </button>
      </div>

      <div className="guidance">
        <strong className="bold-face">{guidance}</strong>
        <span>
          Face the camera · Keep hands inside the frame · Use good lighting
        </span>
      </div>
    </section>
  );
}

function PredictionPanel({
  state,
  prediction,
  models,
  model,
  setModel,
}: {
  state: AppState;
  prediction: Prediction | null;
  models: string[];
  model: string;
  setModel: (model: string) => void;
}) {
  const [open, setOpen] = useState(false);
  const isHigh = state === "high";
  const waiting = !prediction?.sign;

  const sign = waiting ? "Waiting for sign..." : prediction!.sign!.toUpperCase();
  const score = waiting ? 0 : pct(prediction!.confidence);
  const message = waiting
    ? state === "nohands"
      ? "Waiting for hands..."
      : "Waiting for sign..."
    : isHigh
      ? "High confidence, added to your sentence"
      : "Low confidence, try again";

  const guesses: Array<[string, number | null]> = waiting
    ? [["—", null], ["—", null], ["—", null]]
    : prediction!.top3.map((g) => [g.sign.toUpperCase(), pct(g.confidence)]);

  return (
    <section className={`panel prediction-panel ${isHigh ? "is-high" : ""}`}>
      <div className="current-prediction">
        <h2 className="bold-face">Predicted Sign</h2>

        <strong
          className={`predicted-sign bold-face ${waiting ? "is-waiting" : ""} ${
            isHigh ? "red" : ""
          }`}
        >
          {sign}
        </strong>

        {state === "idle" && (
          <p className="idle-helper">Start your camera to see predictions.</p>
        )}

        <div className="confidence-score">
          <strong className="bold-face">{waiting ? "—%" : `${score}%`}</strong>
          <span>CONFIDENCE</span>
        </div>

        <div className="confidence-track">
          <span className={isHigh ? "high" : "low"} style={{ width: `${score}%` }} />
        </div>

        <p>{message}</p>
      </div>

      <div className="guesses">
        <h3 className="bold-face">Top 3 guesses</h3>

        {guesses.map(([label, value], index) => (
          <div className="guess-row" key={`${label}-${index}`}>
            <strong className="bold-face">{label}</strong>

            <div className="guess-track">
              {value !== null && (
                <span className={isHigh ? "high" : "low"} style={{ width: `${value}%` }} />
              )}
            </div>

            <span>{value === null ? "—" : `${value}%`}</span>
          </div>
        ))}
      </div>

      <div className="model-selector">
        <span>Model</span>

        <button
          className="model-button"
          onClick={() => setOpen((current) => !current)}
          aria-haspopup="listbox"
          aria-expanded={open}
        >
          <span>{model}</span>
          <span aria-hidden="true">⌄</span>
        </button>

        {open && (
          <div className="model-options" role="listbox">
            {models.map((option) => (
              <button
                className={option === model ? "selected" : ""}
                key={option}
                onClick={() => {
                  setModel(option);
                  setOpen(false);
                }}
                role="option"
                aria-selected={option === model}
              >
                {option}
              </button>
            ))}
          </div>
        )}
      </div>
    </section>
  );
}

function QuestionsPanel({
  onSelect,
}: {
  onSelect: (question: Question) => void;
}) {
  return (
    <aside className="panel questions-panel">
      <h2 className="bold-face">Questions You Can Sign</h2>

      <p>Select a question to explore its signs.</p>

      <div className="question-list">
        {questions.map((item) => (
          <button
            className="question-item"
            key={item.question}
            onClick={() => onSelect(item)}
          >
            <span>{item.question}</span>
            <small>{item.words.join(" · ")}</small>
          </button>
        ))}
      </div>
    </aside>
  );
}

function SentenceBuilder({
  signs,
  clear,
  ask,
  asking,
  answer,
  error,
}: {
  signs: Sign[];
  clear: () => void;
  ask: () => void;
  asking: boolean;
  answer: string | null;
  error: string | null;
}) {
  return (
    <>
      <section className="sentence-builder">
        <div className="sentence-title">
          <strong className="bold-face">Sentence builder</strong>
          <span>Your recognized signs</span>
        </div>

        <div className="recognized-words">
          {signs.length ? (
            signs.map((s, i) => (
              <span className="word-chip bold-face" key={`${s.word}-${i}`}>
                {s.word.toUpperCase()}
                {s.alt && (
                  <span style={{ opacity: 0.55, fontSize: "0.75em" }}> / {s.alt.sign.toUpperCase()}?</span>
                )}
              </span>
            ))
          ) : (
            <span className="empty-sentence">Recognized words will appear here.</span>
          )}
        </div>

        <button
          className="primary-button bold-face"
          onClick={ask}
          disabled={!signs.length || asking}
        >
          {asking ? "Asking…" : "Ask"}
        </button>

        <button className="secondary-button bold-face" onClick={clear}>
          Clear
        </button>
      </section>

      {(answer || error) && (
        <section className={`answer-box ${error ? "is-error" : ""}`}>
          <strong className="bold-face">{error ? "Something went wrong" : "Answer"}</strong>
          <p style={{ whiteSpace: "pre-line" }}>{error ?? answer}</p>
        </section>
      )}
    </>
  );
}

function Vocabulary({
  highlighted,
  state,
}: {
  highlighted: string[];
  state: AppState;
}) {
  return (
    <section className="vocabulary">
      <div className="vocabulary-heading">
        <h2 className="bold-face">Supported Signs (11)</h2>

        <p>
          {state === "high"
            ? "Red glow = current prediction"
            : "Reference handshapes · 11-word vocabulary"}
        </p>
      </div>

      <div className="sign-grid">
        {vocabulary.map((word) => (
          <div
            className={`sign-card ${highlighted.includes(word) ? "active" : ""}`}
            key={word}
          >
            <div>REFERENCE</div>
            <strong className="bold-face">{word}</strong>
          </div>
        ))}
      </div>
    </section>
  );
}

function Footer({ state, apiUp }: { state: AppState; apiUp: boolean | null }) {
  const status = {
    idle: "CAMERA OFF",
    ready: "LIVE RECOGNITION",
    recording: "RECORDING",
    predicting: "ANALYZING",
    high: "LIVE RECOGNITION",
    low: "LOW CONFIDENCE",
    nohands: "TRACKING LOST",
  }[state];

  return (
    <footer>
      <span>CSC 410 AI Project · The University of Tampa</span>
      <span>
        {apiUp === false ? "BACKEND OFFLINE · " : ""}
        {status}
      </span>
    </footer>
  );
}

// -------------------------------------------------------------------- app

export default function App() {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);

  const [state, setState] = useState<AppState>("idle");
  const [prediction, setPrediction] = useState<Prediction | null>(null);
  const [signs, setSigns] = useState<Sign[]>([]);
  const [highlighted, setHighlighted] = useState<string[]>([]);
  const [models, setModels] = useState<string[]>(["Random Forest"]);
  const [model, setModel] = useState("Random Forest");
  const [apiUp, setApiUp] = useState<boolean | null>(null);
  const [minConfidence, setMinConfidence] = useState(0.7);
  const [answer, setAnswer] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [asking, setAsking] = useState(false);

  useEffect(() => {
    fetch("/api/health")
      .then((r) => r.json())
      .then((h) => {
        setApiUp(true);
        setModels(h.models);
        setModel(h.models[0]);
        setMinConfidence(h.min_confidence);
      })
      .catch(() => setApiUp(false));
  }, []);

  const stopCamera = () => {
    streamRef.current?.getTracks().forEach((t) => t.stop());
    streamRef.current = null;
    if (videoRef.current) videoRef.current.srcObject = null;
  };

  useEffect(() => stopCamera, []);

  const startCamera = async () => {
    setError(null);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: 640, height: 480 },
        audio: false,
      });
      streamRef.current = stream;
      if (videoRef.current) videoRef.current.srcObject = stream;
      setState("ready");
    } catch {
      setError("Could not access the webcam. Check your browser's camera permission.");
    }
  };

  const recordSign = () => {
    const stream = streamRef.current;
    if (!stream) return;

    const chunks: Blob[] = [];
    const recorder = new MediaRecorder(stream, { mimeType: "video/webm" });
    recorder.ondataavailable = (e) => e.data.size && chunks.push(e.data);

    recorder.onstop = async () => {
      setState("predicting");
      setError(null);
      try {
        const result = await apiPredict(new Blob(chunks, { type: "video/webm" }));
        setPrediction(result);

        if (!result.hands_detected || !result.sign) {
          setState("nohands");
          setHighlighted([]);
          return;
        }

        const second = result.top3[1];
        const sure = result.confidence >= minConfidence;
        // Not sure of one word, but sure it's one of two: add it and let the AI pick
        const eitherOr = !sure && !!second && result.confidence + second.confidence >= minConfidence;
        const good = sure || eitherOr;
        setState(good ? "high" : "low");
        setHighlighted([result.sign.toUpperCase()]);
        if (good) {
          const alt = eitherOr || (second && second.confidence >= ALT_MIN) ? second : undefined;
          setSigns((s) => [...s, { word: result.sign!, confidence: result.confidence, alt }]);
          setAnswer(null);
        }
      } catch (err) {
        setState("ready");
        setError(err instanceof Error ? err.message : String(err));
      }
    };

    setState("recording");
    recorder.start();
    setTimeout(() => recorder.state !== "inactive" && recorder.stop(), CLIP_MS);
  };

  const reset = () => {
    stopCamera();
    setState("idle");
    setPrediction(null);
    setSigns([]);
    setHighlighted([]);
    setAnswer(null);
    setError(null);
  };

  const ask = async () => {
    setAsking(true);
    setError(null);
    setAnswer(null);
    try {
      const reply = await apiRespond(signs);
      // Show what the AI understood the signs to mean, then its answer
      setAnswer(reply.question ? `Understood as: "${reply.question}"\n\n${reply.answer}` : reply.answer);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setAsking(false);
    }
  };

  return (
    <div className="app-shell">
      <Header />

      <main>
        <EditorialIntro />

        <div className="workspace">
          <CameraPanel
            state={state}
            videoRef={videoRef}
            hands={prediction ? prediction.hands_detected : null}
            onStart={startCamera}
            onRecord={recordSign}
            onReset={reset}
          />

          <PredictionPanel
            state={state}
            prediction={prediction}
            models={models}
            model={model}
            setModel={setModel}
          />

          <QuestionsPanel
            onSelect={(question) => {
              // Lets you test the LLM without signing: treated as 100% confidence.
              setSigns(question.words.map((word) => ({ word, confidence: 1 })));
              setHighlighted(question.words);
              setAnswer(null);
            }}
          />
        </div>

        <SentenceBuilder
          signs={signs}
          clear={() => {
            setSigns([]);
            setHighlighted([]);
            setAnswer(null);
          }}
          ask={ask}
          asking={asking}
          answer={answer}
          error={error}
        />

        <Vocabulary highlighted={highlighted} state={state} />

        <Footer state={state} apiUp={apiUp} />
      </main>
    </div>
  );
}
