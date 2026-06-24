from datasets import load_from_disk
import json
import torch
from tqdm import tqdm
from sklearn.metrics import classification_report, accuracy_score
from peft import PeftModel, PeftConfig

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    )

dataset = load_from_disk("filtered_broad_genre_dataset")

with open("label2id.json") as f:
    label2id = json.load(f)

with open("id2label.json") as f:
    id2label = json.load(f)

id2label = {int(k): v for k, v in id2label.items()}

tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")

base_model = AutoModelForSequenceClassification.from_pretrained(
    'distilbert-base-uncased',
    num_labels=len(id2label),
    id2label=id2label,
    label2id=label2id
)

# To load the latest checkpoint from the disk
checkpoint_path = "./distilbert-base-uncased-fine-tuned-lora-new/checkpoint-20930"

peft_config = PeftConfig.from_pretrained(checkpoint_path, local_files_only=True)
trained_model = AutoModelForSequenceClassification.from_pretrained(
    peft_config.base_model_name_or_path,
    num_labels=len(id2label),
    id2label=id2label,
    label2id=label2id
)
trained_model = PeftModel.from_pretrained(trained_model, checkpoint_path, local_files_only=True)

print("Dataset splits:", dataset.keys())
print("Validation dataset size:", len(dataset["validation"]))
print("Columns in validation dataset:", dataset["validation"].column_names)
print("First example:", dataset["validation"][0])

def evaluate_on_example(model, text, label):
    model.eval()
    with torch.no_grad():
        inputs = tokenizer(text, return_tensors="pt", truncation=True, padding="max_length", max_length=512)
        outputs = model(**inputs)
        predictions = torch.argmax(outputs.logits, dim=1).item()
        return predictions, label

# Function to evaluate a model on the entire validation set (~4000 Ssamples)
def evaluate_model(model, dataset):
    predictions = []
    labels = []
    first_example = dataset[0]
    potential_text_columns = ["text", "sentence", "input", "content", "plot", "description"]
    text_column = next((col for col in potential_text_columns if col in first_example), None)
    
    if text_column is None:
        for col in first_example:
            if isinstance(first_example[col], str) and len(first_example[col]) > 20:
                text_column = col
                break
    
    if text_column is None:
        raise ValueError("Could not determine text column. Please specify manually.")
    
    label_column = None
    for col in ["label", "labels", "genre", "class"]:
        if col in first_example:
            label_column = col
            break
    
    if label_column is None:
        raise ValueError("Could not determine label column. Please specify manually.")
    
    print(f"Using text column: '{text_column}' and label column: '{label_column}'")
    
    for i in tqdm(range(len(dataset)), desc="Evaluating"):
        example = dataset[i]
        text = example[text_column]

        label = example[label_column]
        if isinstance(label, str) and label in label2id:
            label = label2id[label]
        
        pred, _ = evaluate_on_example(model, text, label)
        predictions.append(pred)
        labels.append(label)
    
    return predictions, labels

# Evaluate base model
print("\nEvaluating base model...")
base_preds, base_labels = evaluate_model(base_model, dataset["validation"])
base_accuracy = accuracy_score(base_labels, base_preds)

# Evaluate trained model
print("\nEvaluating trained LoRA model...")
trained_preds, trained_labels = evaluate_model(trained_model, dataset["validation"])
trained_accuracy = accuracy_score(trained_labels, trained_preds)

# Print results
print("\n===== MODEL ACCURACY  =====")
print(f"Base model accuracy: {base_accuracy:.4f}")
print(f"Trained LoRA model accuracy: {trained_accuracy:.4f}")
print(f"Improvement: {(trained_accuracy - base_accuracy):.4f}")

print("\n===== BASE MODEL CLASSIFICATION REPORT =====")
print(classification_report(base_labels, base_preds, target_names=list(id2label.values())))

print("\n===== TRAINED MODEL CLASSIFICATION REPORT =====")
print(classification_report(trained_labels, trained_preds, target_names=list(id2label.values())))