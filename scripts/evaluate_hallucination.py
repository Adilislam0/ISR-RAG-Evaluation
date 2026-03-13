import pandas as pd
from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline
from tqdm import tqdm
import os

# Load data
df = pd.read_csv("/content/drive/MyDrive/ISR_Project/output/generated_answers_consistency.csv")

# Load NLI model for hallucination detection
print("🔍 Loading NLI model for hallucination detection...")
nli_model = "facebook/bart-large-mnli"
tokenizer = AutoTokenizer.from_pretrained(nli_model)
model = AutoModelForSequenceClassification.from_pretrained(nli_model)
nli = pipeline("text-classification", model=model, tokenizer=tokenizer)

# Process each answer
labels = []
for _, row in tqdm(df.iterrows(), total=len(df)):
    premise = row["Retrieved Context"]
    hypothesis = row["Generated Answer"]

    try:
        result = nli(f"{premise} </s></s> {hypothesis}", return_all_scores=True)[0]
        result_sorted = sorted(result, key=lambda x: x["score"], reverse=True)
        top_label = result_sorted[0]["label"]
        labels.append(top_label)
    except:
        labels.append("error")

# Add to DataFrame
df["Hallucination Label"] = labels

# Save
output_path = "/content/drive/MyDrive/ISR_Project/output/generated_answers_with_hallucination.csv"
df.to_csv(output_path, index=False)
print(f"✅ Saved results to: {output_path}")