# in main.py
''' 
To load from the disk: 

checkpoint_path = "./distilbert-base-uncased-movie-genre-classification/checkpoint-20930"
peft_config = PeftConfig.from_pretrained(checkpoint_path, local_files_only=True)
trained_model = AutoModelForSequenceClassification.from_pretrained(
    peft_config.base_model_name_or_path,
    num_labels=len(id2label),
    id2label=id2label,
    label2id=label2id
)
trained_model = PeftModel.from_pretrained(trained_model, checkpoint_path, local_files_only=True)
'''


# in train.py
from datasets import load_dataset, DatasetDict, Dataset

from transformers import (
    AutoTokenizer,
    AutoConfig, 
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    TrainingArguments,
    Trainer)

from peft import PeftModel, PeftConfig, get_peft_model, LoraConfig
import evaluate
import torch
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

# load model from Hugging Face
model_checkpoint = 'distilbert-base-uncased'

# create the model 
model = AutoModelForSequenceClassification.from_pretrained(
    model_checkpoint, problem_type="single_label_classification", num_labels=8, id2label=id2label, label2id=label2id)
# from_pretrained - to load model weights, not just the configuration of the model

tokenizer = AutoTokenizer.from_pretrained(model_checkpoint, add_prefix_space=True)

# add pad token if none exists
if tokenizer.pad_token is None:
    tokenizer.add_special_tokens({'pad_token': '[PAD]'})
    model.resize_token_embeddings(len(tokenizer))

# create tokenize function
def tokenize_function(examples):
    # extract text
    text = examples["text"]

    #tokenize and truncate text
    tokenizer.truncation_side = "left"
    tokenized_inputs = tokenizer(
        text,
        return_tensors="np",
        truncation=True,
        max_length=512
    )

    return tokenized_inputs


# tokenize training and validation datasets
# tokenized_dataset = dataset.map(tokenize_function, batched=True)
tokenized_dataset = dataset.map(tokenize_function, batched=True, remove_columns=["text"])


# print("Tokenized dataset example:")
# print(tokenized_dataset["train"][0]) 

'''
returns attention masks like: 
[
  [1, 1, 1, 1, 0, 0, 0],
  [1, 1, 1, 1, 1, 1, 1]
]
where 1 means actual token and 0 means padded token
'''

# data collator pads all sequences in a batch to the length of the longest one in that batch
data_collator = DataCollatorWithPadding(tokenizer=tokenizer)


# import accuracy evaluation metric
accuracy = evaluate.load("accuracy")

# define an evaluation function to pass into trainer later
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

# hyperparameters
lr = 2e-5
batch_size = 8
num_epochs = 10

# defining trianing parameters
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


# dataset.py:
'''
label_counts = Counter(example["label"] for example in filtered)
print("Filtered class distribution:")
for label_id, count in label_counts.items():
    print(f"Label '{id2label[label_id]}': {count} examples")
'''


# print(dataset['train'][:5])
# print(len(dataset['train']))
# print(len(dataset['validation']))

