import pandas as pd
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import torch.nn.functional as F

# Load Data
df = pd.read_csv("/content/drive/MyDrive/ISR_Project/output/generated_answers.csv")

# Load NLI Model
model_name = "microsoft/deberta-large-mnli"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name)
model.eval()

# Device setup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)

# Label mapping (0: contradiction, 1: neutral, 2: entailment)
label_map = {0: "Not Faithful", 1: "Neutral", 2: "Faithful"}
results = []

# Evaluation Loop
for idx, row in df.iterrows():
    question = str(row["Question"])
    context = str(row["Retrieved Context"])
    answer = str(row["Generated Answer"])
    premise = context
    hypothesis = f"{question} {answer}"

    inputs = tokenizer(premise, hypothesis, return_tensors="pt", truncation=True, padding=True).to(device)
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        probs = F.softmax(logits, dim=1)
        label_id = torch.argmax(probs, dim=1).item()
        confidence = probs[0][label_id].item()

    results.append({
        "consistency_label": label_map[label_id],
        "confidence": round(confidence, 4)
    })

# Add results to DataFrame
df["QA Consistency Label"] = [r["consistency_label"] for r in results]
df["Consistency Confidence"] = [r["confidence"] for r in results]

# Save
df.to_csv("/content/drive/MyDrive/ISR_Project/output/generated_answers_consistency.csv", index=False)
print("✅ QA Consistency classification complete and saved.")