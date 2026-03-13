import pandas as pd
from sentence_transformers import SentenceTransformer, util

# Load your generated answers
df = pd.read_csv("/content/drive/MyDrive/ISR_Project/output/generated_answers.csv")

# Load embedding model
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# Set similarity threshold
threshold = 0.65

# Evaluate faithfulness
faithfulness_labels = []

for idx, row in df.iterrows():
    context = str(row["Retrieved Context"])
    answer = str(row["Generated Answer"])
    
    # Compute cosine similarity
    score = util.cos_sim(model.encode(answer), model.encode(context))[0][0].item()
    
    # Assign label
    faithful = score >= threshold
    faithfulness_labels.append((score, faithful))

# Add results to DataFrame
df["Faithfulness Score"] = [round(s, 3) for s, _ in faithfulness_labels]
df["Faithful"] = [f for _, f in faithfulness_labels]

# Save output
df.to_csv("/content/drive/MyDrive/ISR_Project/output/generated_answers_faithfulness.csv", index=False)

print("✅ Faithfulness (Binary) Evaluation Complete.")