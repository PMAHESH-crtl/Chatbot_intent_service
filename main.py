from pathlib import Path
from random import choice
import json
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from joblib import load

ROOT = Path(__file__).resolve().parent
MODEL_FILE = ROOT / "models" / "intent_classifier.joblib"
DATA_FILE = ROOT / "data" / "intents.json"

app = FastAPI(title="Intent Chatbot Service")

class Query(BaseModel):
    text: str


def load_intents():
    with DATA_FILE.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_model():
    if not MODEL_FILE.exists():
        raise FileNotFoundError("Model not found. Run train_intent_model.py first.")
    return load(MODEL_FILE)


template = None
model = None
intents = None


@app.on_event("startup")
def startup_event():
    global model, intents
    intents = load_intents()
    model = load_model()


@app.get("/intents")
def get_intents():
    return intents


@app.post("/predict")
def predict(query: Query):
    if not query.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty.")

    prediction = model.predict([query.text])[0]
    for intent in intents.get("intents", []):
        if intent.get("tag") == prediction:
            return {
                "intent": prediction,
                "response": choice(intent.get("responses", [])),
            }

    raise HTTPException(status_code=500, detail="Predicted intent not found in dataset.")


@app.get("/")
def read_root():
    return {
        "message": "Welcome to the Intent Chatbot Service.",
        "usage": "POST /predict with {'text': 'your message'}",
    }
