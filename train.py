from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    TrainingArguments,
    Trainer)

from peft import get_peft_model, LoraConfig
import evaluate
import numpy as np
from datasets import load_from_disk
import json

dataset = load_from_disk("filtered_broad_genre_dataset")

with open("label2id.json") as f:
    label2id = json.load(f)

with open("id2label.json") as f:
    id2label = json.load(f)

id2label = {int(k): v for k, v in id2label.items()}

print("Loaded Dataset succesfully.")


model_checkpoint = 'distilbert-base-uncased'

model = AutoModelForSequenceClassification.from_pretrained(
    model_checkpoint, problem_type="single_label_classification", num_labels=8, id2label=id2label, label2id=label2id)
# from_pretrained - to load model weights, not just the configuration of the model

tokenizer = AutoTokenizer.from_pretrained(model_checkpoint, add_prefix_space=True)

if tokenizer.pad_token is None:
    tokenizer.add_special_tokens({'pad_token': '[PAD]'})
    model.resize_token_embeddings(len(tokenizer))

def tokenize_function(examples):
    text = examples["text"]
    tokenizer.truncation_side = "left"
    tokenized_inputs = tokenizer(
        text,
        return_tensors="np",
        truncation=True,
        max_length=512
    )

    return tokenized_inputs

tokenized_dataset = dataset.map(tokenize_function, batched=True, remove_columns=["text"])

data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

accuracy = evaluate.load("accuracy")

def compute_metrics(p):
    predictions, labels = p
    predictions = np.argmax(predictions, axis=1)

    return {"accuracy": accuracy.compute(predictions=predictions, references=labels)}

peft_config = LoraConfig(task_type="SEQ_CLS",
                        r=8,
                        lora_alpha=64,
                        lora_dropout=0.05,
                        target_modules = ["q_lin", "k_lin", "v_lin", "out_lin"])

model = get_peft_model(model, peft_config)

# model.print_trainable_parameters() 
# trainable params: 648,219 || all params: 67,622,454 || trainable%: 0.9586

lr = 2e-5
batch_size = 8
num_epochs = 10

training_args = TrainingArguments(
    output_dir=model_checkpoint + "-movie-genre-classificationw",
    learning_rate=lr,
    per_device_train_batch_size=batch_size,
    per_device_eval_batch_size=batch_size,
    num_train_epochs=num_epochs,
    weight_decay=0.01,
    evaluation_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    warmup_ratio=0.1,  
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset["train"],
    eval_dataset=tokenized_dataset["validation"],
    tokenizer=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
)

trainer.train()
print("Training finished succesfully.")
