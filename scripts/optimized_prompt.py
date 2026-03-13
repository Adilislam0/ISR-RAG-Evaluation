import pandas as pd
import csv
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import torch
import os

# Paths
input_csv = "data/optimized_prompts.csv"
output_csv = "output/optimized_generated_answers.csv"
os.makedirs("output", exist_ok=True)

# Load optimized prompts
df = pd.read_csv(input_csv)
prompts = df["Optimized Prompt"].tolist()
questions = df["Question"].tolist()
contexts = df["Retrieved Context"].tolist()

# Load your generation model (Mistral)
model_id = "mistralai/Mistral-7B-Instruct-v0.1"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    device_map="auto"
)
generator = pipeline("text-generation", model=model, tokenizer=tokenizer)

# Generation config
gen_config = {
    "do_sample": True,
    "temperature": 0.7,
    "max_new_tokens": 150,
    "pad_token_id": tokenizer.eos_token_id
}

# Generate and save
with open(output_csv, "w", newline='', encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["Question", "Retrieved Context", "Optimized Prompt", "Generated Answer"])

    for q, ctx, prompt in zip(questions, contexts, prompts):
        try:
            result = generator(prompt, **gen_config)
            answer = result[0]["generated_text"].split("Answer:")[-1].strip()
        except Exception as e:
            answer = f"ERROR: {e}"
        writer.writerow([q, ctx, prompt, answer])

print(f"\n✅ Saved optimized answers to: {output_csv}")s