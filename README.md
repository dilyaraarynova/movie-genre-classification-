# Movie Genre Classification

Fine-tuned DistilBERT with LoRA (PEFT) for movie genre classification from plot descriptions. Trained on a cleaned and balanced subset of the IMDb genre dataset.

**Model on Hugging Face:** [dilyaraarynova/distilbert-base-uncased-movie-genre-classification](https://huggingface.co/dilyaraarynova/distilbert-base-uncased-movie-genre-classification)

---

## Results

| Model                       | Accuracy  |
| --------------------------- | --------- |
| Base DistilBERT (untrained) | 11.7%     |
| Fine-tuned with LoRA        | **67.7%** |

LoRA updates only **0.96% of model parameters**, making training efficient on consumer hardware.

---

## Genres

8 genres: `action`, `comedy`, `documentary`, `drama`, `horror`, `music`, `romance`, `thriller`

---

## Dataset

Based on [IMDb Genre Classification Dataset](https://www.kaggle.com/datasets/hijest/genre-classification-dataset-imdb) from Kaggle, with the following modifications:

- Reduced from 27 → 8 genre labels by merging related categories
- Balanced to 1,000–3,000 samples per genre
- Final split: **16,737 train / 4,185 validation**

---

## Project Structure

| File               | Description                                        |
| ------------------ | -------------------------------------------------- |
| `main.py`          | REST API for inference (FastAPI)                   |
| `train.py`         | Fine-tunes DistilBERT with LoRA                    |
| `dataset.py`       | Cleans and balances the raw dataset                |
| `evaluaion.py`     | Evaluates model accuracy on test set               |
| `drift_check.py`   | Analyses request logs for input distribution shift |
| `Dockerfile`       | Containerises the API for deployment               |
| `requirements.txt` | Python dependencies                                |

---

## Run the API locally

**Option 1 — Python**

```bash
pip install -r requirements.txt
uvicorn main:app --reload
```

**Option 2 — Docker**

```bash
docker build -t movie-genre-classifier .
docker run -p 8000:8000 movie-genre-classifier
```

API will be available at `http://localhost:8000`

---

## Example request

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"text": "A family moves into an old house, only to discover it is haunted by the spirits of its former residents."}'
```

Response:

```json
{
  "genre": "horror",
  "confidence": 0.934,
  "input_length": 19
}
```

---

## Endpoints

| Endpoint   | Method | Description                                  |
| ---------- | ------ | -------------------------------------------- |
| `/predict` | POST   | Returns predicted genre and confidence score |
| `/health`  | GET    | Health check                                 |

---

## Monitoring

Every prediction is logged to `inference_log.jsonl`. Run the drift check script to analyse trends over time:

```bash
python drift_check.py
```

This reports average confidence, input length distribution, and genre prediction counts — flagging potential concept drift when the incoming data shifts from training distribution.

---

## How to reproduce training

```bash
python dataset.py     # preprocess and balance dataset
python train.py       # fine-tune with LoRA
python evaluaion.py   # evaluate on test set
```
