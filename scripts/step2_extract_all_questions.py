import json
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SQUAD_FILE = os.path.join(BASE_DIR, "data", "squad", "raw", "train-v2.0.json")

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

print("Total valid questions extracted:", len(all_questions))
