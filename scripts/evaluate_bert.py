import pandas as pd
from bert_score import score

# Load data
df = pd.read_csv("/content/drive/MyDrive/ISR_Project/output/generated_answers.csv")
predictions = df["Generated Answer"].astype(str).tolist()

with open("/content/drive/MyDrive/ISR_Project/experiments/reference_answers.txt", "r", encoding="utf-8") as f:
    references = [line.strip() for line in f if line.strip()]

# Check alignment
assert len(predictions) == len(references), "Mismatch between predictions and references!"

# Compute BERTScore
P, R, F1 = score(predictions, references, lang="en", verbose=True)

# Print average results
print("\n🟢 BERTScore:")
print(f"Precision: {P.mean():.4f}")
print(f"Recall:    {R.mean():.4f}")
print(f"F1 Score:  {F1.mean():.4f}")