import pandas as pd
from sentence_transformers import SentenceTransformer, util
import matplotlib.pyplot as plt

# Load Data
df = pd.read_csv("/content/drive/MyDrive/ISR_Project/output/generated_answers.csv")

# Load Embedding Model
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# Score Computation
scores = []
for idx, row in df.iterrows():
    context = str(row["Retrieved Context"])
    answer = str(row["Generated Answer"])
    score = util.cos_sim(model.encode(answer), model.encode(context))[0][0].item()
    scores.append(score)

# Store & Save
df["Semantic Faithfulness Score"] = scores
df.to_csv("/content/drive/MyDrive/ISR_Project/output/generated_answers_faithfulness_score.csv", index=False)

# Optional: Plot
plt.hist(scores, bins=20, color='skyblue', edgecolor='black')
plt.title("Semantic Faithfulness Score Distribution")
plt.xlabel("Cosine Similarity")
plt.ylabel("Frequency")
plt.grid(True)
plt.savefig("/content/drive/MyDrive/ISR_Project/output/faithfulness_score_distribution.png")
plt.show()

print("📊 Semantic Faithfulness Scores computed and saved.")