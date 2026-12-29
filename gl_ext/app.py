# app.py — FULL RADAR LOGGING VERSION
import os
import time
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.environ.get("MODEL_PATH", r"C:\my_notebook\eda\results\checkpoint-462")
BASELINE_MODEL_PATH = os.path.join(SCRIPT_DIR, "model_baseline", "model.joblib")

print("\n===================================")
print("PRODUCTIVITY AI SERVER STARTING")
print("===================================\n")

print("[1] Loading model...")
t0 = time.time()

USE_DISTILBERT = os.path.isdir(MODEL_PATH)

if USE_DISTILBERT:
    import torch
    from transformers import DistilBertTokenizer, DistilBertForSequenceClassification

    tokenizer = DistilBertTokenizer.from_pretrained(MODEL_PATH)
    model = DistilBertForSequenceClassification.from_pretrained(MODEL_PATH)
    model.eval()
    MODEL_BACKEND = f"distilbert ({MODEL_PATH})"
    print(f"[OK] DistilBERT model loaded in {time.time() - t0:.2f}s")
    print(f"[OK] Device: {'CUDA' if torch.cuda.is_available() else 'CPU'}")
elif os.path.isfile(BASELINE_MODEL_PATH):
    import joblib

    baseline_pipeline = joblib.load(BASELINE_MODEL_PATH)
    MODEL_BACKEND = f"sklearn-tfidf-logreg ({BASELINE_MODEL_PATH})"
    print(f"[OK] Baseline sklearn model loaded in {time.time() - t0:.2f}s")
else:
    raise FileNotFoundError(
        f"No model found at '{MODEL_PATH}' or '{BASELINE_MODEL_PATH}'. "
        "Run train_baseline.py or set MODEL_PATH to a trained DistilBERT checkpoint."
    )

print("\n===================================\n")

app = FastAPI()

# ---- DATA CLASSES ----


class PredictRequest(BaseModel):
    text: str


class TabEvent(BaseModel):
    url: str
    page_type: str  # "youtube" or "webpage"


# ---- ROUTES ----


@app.post("/tab-event")
async def tab_event(event: TabEvent):
    print("\nTAB EVENT RECEIVED")
    print(f"URL: {event.url}")
    print(f"TYPE: {event.page_type.upper()}")
    print("====================================")
    return {"status": "logged"}


@app.post("/predict")
async def predict(req: PredictRequest):

    print("\nSCRAPE RECEIVED")
    print("--------------------------------")
    preview = req.text[:200].replace("\n", " ")
    print(f"Scraped text (first 200 chars):\n{preview}")

    t_inf = time.time()
    print("[2] Running model inference...")

    if USE_DISTILBERT:
        inputs = tokenizer(
            req.text, return_tensors="pt", truncation=True, max_length=512
        )
        with torch.no_grad():
            outputs = model(**inputs)
            probs = torch.softmax(outputs.logits, dim=1)[0]
        prod_prob = float(probs[0])
        unprod_prob = float(probs[1])
    else:
        probs = baseline_pipeline.predict_proba([req.text])[0]
        prod_prob = float(probs[0])
        unprod_prob = float(probs[1])

    dt = time.time() - t_inf
    print(f"Inference time: {dt:.3f}s")
    print(f"Productive: {prod_prob:.4f}")
    print(f"Unproductive: {unprod_prob:.4f}")
    print("====================================\n")

    return {"productive": prod_prob, "unproductive": unprod_prob}


@app.get("/health")
async def health():
    print("HEALTH CHECK")
    return {"status": "OK", "model": MODEL_BACKEND}


if __name__ == "__main__":
    print("Server running at http://127.0.0.1:8000")
    uvicorn.run(app, host="127.0.0.1", port=8000)
