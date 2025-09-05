import numpy as np
from datasets import load_dataset
from transformers import T5Tokenizer, T5ForConditionalGeneration, Trainer, TrainingArguments
from transformers import DataCollatorWithPadding
import torch

dataset = load_dataset("jhan21/amazon-beauty-reviews-dataset", split="train")
dataset.to_pandas().sample(10)

wanted_features = ["rating", "title", "text", "verified_purchase"]

dataset = dataset.remove_columns([x for x in dataset.features if x not in wanted_features])

dataset = dataset.filter(lambda x: x['verified_purchase'] and x['text'] is not None and len(x['text']) > 100)
dataset = dataset.shuffle(42).select(range(40000))

dataset = dataset.class_encode_column("rating")
dataset = dataset.train_test_split(test_size=0.1, seed=42, stratify_by_column="rating")

train_dataset = dataset['train']
test_dataset = dataset['test']

MODEL_NAME = 't5-base'

tokenizer = T5Tokenizer.from_pretrained(MODEL_NAME)

def preprocess_data(examples):
    examples['prompt'] = [f'review: {title}, {rating} Stars!' for title, rating in zip(examples['title'], examples['rating'])]
    examples['response'] = [f'{text}' for text in zip(examples['text'])]

    inputs = tokenizer(examples['prompt'], padding='max_length', truncation=True, max_length=128)
    targets = tokenizer(examples['response'], padding="max_length", truncation=True, max_length=128)

    inputs.update({'labels': targets['input_ids']})

    return inputs

train_dataset = train_dataset.map(preprocess_data, batched=True)
test_dataset = test_dataset.map(preprocess_data, batched=True)

data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

model = T5ForConditionalGeneration.from_pretrained(MODEL_NAME)

TRAINING_OUTPUT = ".models/t5_fine-tunned_reviews"

training_args = TrainingArguments(
    output_dir=TRAINING_OUTPUT,
    num_train_epochs=2,
    per_device_train_batch_size=12,
    per_device_eval_batch_size=12,
    save_strategy="epoch"
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    data_collator=data_collator,
)

trainer.train() 

model = T5ForConditionalGeneration.from_pretrained(TRAINING_OUTPUT)


def generate_review(text):
    inputs = tokenizer("review: " + text, return_tensors='pt', max_length=512, padding='max_length', truncation=True)
    outputs = model.generate(inputs['input_ids'], max_length=128, no_repeat_ngram_size=3, num_beams=6, early_stopping=True)
    summary = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return summary

# Generating reviews for random products
random_products = test_dataset.shuffle(42).select(range(10))['product_title']

print(generate_review(random_products[0] + ", 3 Stars!"))
print(generate_review(random_products[1] + ", 5 Stars!"))
print(generate_review(random_products[2] + ", 2 Stars!"))