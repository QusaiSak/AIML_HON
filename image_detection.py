import warnings
warnings.filterwarnings("ignore")

import gc
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import accuracy_score
from imblearn.over_sampling import RandomOverSampler
import torch
from transformers import (TrainingArguments, Trainer, ViTImageProcessor,
                          ViTForImageClassification)
from datasets import Dataset, ClassLabel, Image

# Check for MPS availability and set device
if torch.backends.mps.is_available():
    device = torch.device("mps")
    print("Using MPS (Metal Performance Shaders) for GPU acceleration")
elif torch.cuda.is_available():
    device = torch.device("cuda")
    print("Using CUDA for GPU acceleration")
else:
    device = torch.device("cpu")
    print("Using CPU")

# Prepare dataset
image_paths = []
labels = []
image_dir = Path('Oily-Dry-Skin-Types/')
for file in sorted(image_dir.glob('*/*/*.*')):
    if file.suffix.lower() in ['.jpg', '.jpeg', '.png']:
        image_paths.append(str(file))
        labels.append(file.parts[-2])  # Label as folder name

df = pd.DataFrame({'image': image_paths, 'label': labels})
y = df[['label']]
df, y_resampled = RandomOverSampler(random_state=83).fit_resample(df, y)
df['label'] = y_resampled

dataset = Dataset.from_pandas(df).cast_column("image", Image())
labels_list = sorted(list(set(df['label'])))
label2id = {label: i for i, label in enumerate(labels_list)}
id2label = {i: label for label, i in label2id.items()}

ClassLabels = ClassLabel(num_classes=len(labels_list), names=labels_list)

def map_label2id(example):
    example['label'] = ClassLabels.str2int(example['label'])
    return example

dataset = dataset.map(map_label2id, batched=True)
dataset = dataset.cast_column('label', ClassLabels)
dataset = dataset.train_test_split(test_size=0.4, stratify_by_column="label")

train_data = dataset['train']
test_data = dataset['test']

model_name = "google/vit-base-patch16-224-in21k"
processor = ViTImageProcessor.from_pretrained(model_name)

def preprocess_function(examples):
    images = [image.convert("RGB") for image in examples["image"]]
    inputs = processor(images, return_tensors="pt")
    inputs["labels"] = examples["label"]
    return inputs

train_data = train_data.map(preprocess_function, batched=True)
test_data = test_data.map(preprocess_function, batched=True)

model = ViTForImageClassification.from_pretrained(model_name, num_labels=len(labels_list))
model.config.id2label = id2label
model.config.label2id = label2id

# Move model to MPS device
model = model.to(device)

training_args = TrainingArguments(
    output_dir='./skin_type_model',
    eval_strategy="epoch",
    save_strategy='epoch',
    learning_rate=5e-5,
    per_device_train_batch_size=8,   # Reduced for MPS stability
    per_device_eval_batch_size=8,    # Reduced for MPS stability
    num_train_epochs=3,
    weight_decay=0.01,
    load_best_model_at_end=True,
    save_total_limit=1,
    logging_dir='./logs',
    report_to="none",
    dataloader_pin_memory=False,     # Disable pin memory for MPS
    use_mps_device=True if device.type == "mps" else False,  # Enable MPS
)

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = logits.argmax(axis=1)
    accuracy = accuracy_score(labels, preds)
    return {"accuracy": accuracy}

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_data,
    eval_dataset=test_data,
    compute_metrics=compute_metrics,
    tokenizer=processor,
)

print(f"Starting training on {device}")
trainer.train()
trainer.save_model("./skin_type_model")
processor.save_pretrained("./skin_type_model")
print("Model and processor saved in ./skin_type_model")

# Clean up GPU memory
if device.type == "mps":
    torch.mps.empty_cache()
elif device.type == "cuda":
    torch.cuda.empty_cache()
