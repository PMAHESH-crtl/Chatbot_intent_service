# Intent Chatbot Service

A simple Python chatbot project that classifies user intents and serves responses via a FastAPI endpoint.

## Project Summary

This project builds a small intent classification system for chatbot interactions using JSON intent definitions, scikit-learn, and FastAPI.

## Features

- Intent classification with a logistic regression model
- JSON-based training dataset
- Training script to generate a saved model
- API server with a `/predict` endpoint
- Simple web UI for demo interactions

## Setup

1. Create a Python virtual environment:

```bash
python -m venv .venv
.\.venv\Scripts\activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Train the intent classifier:

```bash
python train_intent_model.py
```

4. Start the API server:

```bash
uvicorn main:app --reload
```

5. Open the demo in a browser:

```bash
http://127.0.0.1:8000/
```

## API Endpoints

- `POST /predict` - Predict intent from user text
- `GET /intents` - List available intents and example utterances
- `GET /` - Demo chat UI

## Example request

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "Hi, can you help me?"}'
```

## Evaluation

This repository includes a training script that prints a classification report after training. The model is intentionally small and easy to extend for more intents, additional training examples, or richer NLP preprocessing.
