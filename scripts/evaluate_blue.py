import pandas as pd
import json
from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction

# Load generated answers CSV
df = pd.read_csv("/content/drive/MyDrive/ISR_Project/output/generated_answers.csv")

# Clean and drop rows with missing values
df = df.dropna(subset=["Generated Answer"])

# Load reference answers from TXT file (one per line)
with open("/content/drive/MyDrive/ISR_Project/experiments/reference_answers.txt", "r", encoding="utf-8") as f:
    reference_lines = [line.strip() for line in f if line.strip()]

# Validate matching lengths
assert len(df) == len(reference_lines), f"Mismatch: {len(df)} answers vs {len(reference_lines)} references"

# Tokenize and prepare for BLEU
refs = [[ref.split()] for ref in reference_lines]
hyps = [gen.split() for gen in df["Generated Answer"].tolist()]

# Compute BLEU with smoothing
smoothie = SmoothingFunction().method4
bleu_score = corpus_bleu(refs, hyps, smoothing_function=smoothie)

print(f"🔵 BLEU Score: {round(bleu_score * 100, 2)}")