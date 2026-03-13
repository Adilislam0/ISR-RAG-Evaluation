import pandas as pd
import json
from rouge_score import rouge_scorer, scoring

# Load generated answers
df = pd.read_csv("/content/drive/MyDrive/ISR_Project/output/generated_answers.csv")
hypotheses = df["Generated Answer"].astype(str).tolist()

# Load reference answers from JSON
with open("/content/drive/MyDrive/ISR_Project/experiments/reference_answers.txt", "r", encoding="utf-8") as f:
    references = [line.strip() for line in f if line.strip()]



# Check alignment
assert len(hypotheses) == len(references), f"Mismatch: {len(hypotheses)} hyps vs {len(references)} refs"

# Set up ROUGE scorer
scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
aggregator = scoring.BootstrapAggregator()

# Score each pair
for ref, hyp in zip(references, hypotheses):
    scores = scorer.score(ref, hyp)
    aggregator.add_scores(scores)

# Aggregate and print
result = aggregator.aggregate()
print("\n🔴 ROUGE Scores:")
# Print ROUGE scores when values are tuples like: (precision, recall, f1)
for k, v in scores.items():
    precision, recall, f1 = v
    print(f"{k.upper()} - Precision: {precision:.2%}, Recall: {recall:.2%}, F1: {f1:.2%}")