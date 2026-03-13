import json
import random
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SQUAD_FILE = os.path.join(BASE_DIR, "data", "squad", "raw", "train-v2.0.json")
OUTPUT_FILE = os.path.join(BASE_DIR, "experiments", "questions_150.txt")

NUM_QUESTIONS = 150
RANDOM_SEED = 42

with open(SQUAD_FILE, "r", encoding="utf-8") as f:
    squad = json.load(f)

all_questions = []

for article in squad["data"]:
    for para in article["paragraphs"]:
        context = para["context"]
        for qa in para["qas"]:
            if qa["answers"]:
                all_questions.append({
                    "id": qa["id"],
                    "question": qa["question"],
                    "reference_answer": qa["answers"][0]["text"],
                    "context": context
                })

random.seed(RANDOM_SEED)
selected = random.sample(all_questions, NUM_QUESTIONS)

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    json.dump(selected, f, indent=2, ensure_ascii=False)

print(f"Saved {NUM_QUESTIONS} questions to:")
print(OUTPUT_FILE)
