import random
from datasets import Dataset, DatasetDict
from collections import defaultdict
import json

with open('/Users/dilyaraarynova/FineTuning Project2/train_data.txt', 'r', encoding='utf-8') as f1, \
     open('/Users/dilyaraarynova/FineTuning Project2/train_data2.txt', 'r', encoding='utf-8') as f2:
    lines = f1.readlines() + f2.readlines()

random.shuffle(lines)

# Group 27 specific genres into 8 broad categories for simpler classification
broad_genres = {
    'drama': ['drama', 'biography', 'history', 'war'],
    'comedy': ['comedy'],
    'documentary': ['documentary'],
    'action': ['action', 'adventure', 'sci-fi', 'thriller', 'fantasy'],
    'romance': ['romance'],
    'horror': ['horror', 'mystery'],
    'animation': ['animation', 'family'],
    'music': ['music', 'musical']
}

genre_to_broad = {}
for broad, specific_genres in broad_genres.items():
    for g in specific_genres:
        genre_to_broad[g] = broad

parsed_by_label = defaultdict(list)
print(parsed_by_label)

def parse_line(line):
    parts = line.strip().split(" ::: ")
    if len(parts) != 4:
        return None

    _, title, genre, desc = parts
    genre = genre.lower()

    if genre not in genre_to_broad:
        return None

    broad_genre = genre_to_broad[genre]
    return {
        "text": f"{title}. {desc}",
        "label": broad_genre
    }

for line in lines:
    example = parse_line(line)
    if example:
        parsed_by_label[example["label"]].append(example)

filtered = []
for label, examples in parsed_by_label.items():
    if len(examples) >= 1000:
        capped = examples[:min(3000, len(examples))]
        filtered.extend(capped)

random.shuffle(filtered)

label2id = {}
id2label = {}
label_counter = 0

for ex in filtered:
    label = ex["label"]
    if label not in label2id:
        label2id[label] = label_counter
        id2label[label_counter] = label
        label_counter += 1
    ex["label"] = label2id[label]


train_size = int(0.8 * len(filtered))
train_data = filtered[:train_size]
val_data = filtered[train_size:]

dataset = DatasetDict({
    "train": Dataset.from_list(train_data),
    "validation": Dataset.from_list(val_data)
})

dataset.save_to_disk("filtered_broad_genre_dataset")

with open("label2id.json", "w") as f:
    json.dump(label2id, f)

with open("id2label.json", "w") as f:
    json.dump(id2label, f)

print("\nFiltered dataset saved to 'filtered_broad_genre_dataset'.")
print("Label mappings saved to 'label2id.json' and 'id2label.json'.")

