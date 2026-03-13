import json
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILE = os.path.join(BASE_DIR, "experiments", "questions_150.json")

with open(FILE, "r", encoding="utf-8") as f:
    data = json.load(f)

print("Total questions:", len(data))
print("\nSample question:")
print("Question:", data[0]["question"])
print("Reference answer:", data[0]["reference_answer"])
