from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments
)

def preprocess(example):
    example['prompt'] = f"{example['instruction']} {example['input']} {example['output']}"

    return example

def tokenize_dataset(dataset):
    tokenize_dataset = dataset.map(lambda example:tokenizer(example['prompt'], truncation=True, max_length=128), batched=True, remove_columns=['prompt'])
    return tokenize_dataset

dataset = load_dataset('hakurei/open-instruct-v1', split='train')
dataset.to_pandas().sample(20)

dataset = dataset.map(preprocess, remove_columns=['instruction', 'input', 'output'])

dataset = dataset.shuffle(seed=42).select(range(10000)).train_test_split(test_size=0.1)

train_dataset = dataset['train']
test_dataset = dataset['test']

MODEL_NAME = 'microsoft/DialoGPT-medium'

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
tokenizer.pad_token = tokenizer.eos_token

train_dataset = tokenize_dataset(train_dataset)
test_dataset = tokenize_dataset(test_dataset)

model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)

data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

training_args = TrainingArguments(
    output_dir="./diablogpt2-instruct",
    num_train_epochs=1,
    per_device_train_batch_size=8, #maior possivel que n estoure a memoria
    per_device_eval_batch_size=16,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
    data_collator=data_collator
)

model = AutoModelForCausalLM.from_pretrained('./diablogpt2-instruct').to('cuda')

trainer.train()
trainer.save_model()

def generate_text(prompt):
    inputs = tokenizer.encode(prompt, return_tensors='pt').to('cuda')
    outputs = model.generate(inputs, max_length=64, pad_token_id=tokenizer.eos_token_id)
    generated_text = tokenizer.decode(outputs[0], skip_special_token=True)

    return generated_text[:generated_text.rfind('.') + 1]