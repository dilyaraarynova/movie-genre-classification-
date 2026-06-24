import json
import torch
import logging
from datetime import datetime
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from peft import PeftModel, PeftConfig

# --- Logging setup (drift monitor) ---
logging.basicConfig(
    filename="inference_log.jsonl",
    level=logging.INFO,
    format="%(message)s"
)

app = FastAPI()

# --- Load labels ---
with open("label2id.json") as f:
    label2id = json.load(f)

with open("id2label.json") as f:
    id2label = json.load(f)

id2label = {int(k): v for k, v in id2label.items()}

# --- Load model ---
HF_MODEL = "dilyaraarynova/distilbert-base-uncased-movie-genre-classification"

tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")

peft_config = PeftConfig.from_pretrained(HF_MODEL)
model = AutoModelForSequenceClassification.from_pretrained(
    peft_config.base_model_name_or_path,
    num_labels=len(id2label),
    id2label=id2label,
    label2id=label2id
)
model = PeftModel.from_pretrained(model, HF_MODEL)
model.eval()

# --- Request/Response schemas ---
class PredictionRequest(BaseModel):
    text: str

class PredictionResponse(BaseModel):
    genre: str
    confidence: float
    input_length: int

# --- Prediction endpoint ---
@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    inputs = tokenizer(
        request.text,
        return_tensors="pt",
        truncation=True,
        max_length=512
    )

    with torch.no_grad():
        logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=1)
        confidence, predicted_class = torch.max(probs, dim=1)

    genre = id2label[predicted_class.item()]
    conf_value = round(confidence.item(), 4)
    input_len = len(request.text.split())

    # Log for drift monitoring
    log_entry = {
        "timestamp": datetime.utcnow().isoformat(),
        "input_length": input_len,
        "predicted_genre": genre,
        "confidence": conf_value
    }
    logging.info(json.dumps(log_entry))

    return PredictionResponse(
        genre=genre,
        confidence=conf_value,
        input_length=input_len
    )

# --- Health check ---
@app.get("/health")
def health():
    return {"status": "ok"}