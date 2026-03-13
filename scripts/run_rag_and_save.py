import os
import csv
import json
import torch
import faiss
import pickle
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from sentence_transformers import SentenceTransformer

# Paths
index_path = "/content/drive/MyDrive/ISR_Project/data/faiss/wikipedia_index.faiss"
mapping_path = "/content/drive/MyDrive/ISR_Project/data/faiss/doc_mapping.pkl"
questions_path = "/content/drive/MyDrive/ISR_Project/experiments/questions_150.json"
output_path = "/content/drive/MyDrive/ISR_Project/output/generated_answers.csv"

# Load embedding model
print("🔹 Loading embedding model...")
embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# Load FAISS index and doc mapping
print("🔹 Loading FAISS index and document mapping...")
index = faiss.read_index(index_path)
with open(mapping_path, "rb") as f:
    doc_mapping = pickle.load(f)
if isinstance(doc_mapping, dict):
    doc_mapping = list(doc_mapping.values())  # Ensure it's a list

# Load questions
print("🔹 Loading test questions...")
with open(questions_path, "r", encoding="utf-8") as f:
    questions = json.load(f)
question_list = [q["question"] if isinstance(q, dict) else q for q in questions]

# Load generation model (Mistral)
print("🔹 Loading Mistral model...")
model_id = "mistralai/Mistral-7B-Instruct-v0.1"
tokenizer = AutoTokenizer.from_pretrained(model_id)
os.makedirs("offload", exist_ok=True)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    device_map="auto",
    offload_folder="offload",         # ✅ Offload to prevent OOM
    offload_state_dict=True,
    low_cpu_mem_usage=True
)

rag_pipeline = pipeline("text-generation", model=model, tokenizer=tokenizer)

# Generation arguments
gen_args = {
    "do_sample": True,
    "temperature": 0.7,
    "max_new_tokens": 150,
    "pad_token_id": tokenizer.eos_token_id
}

# Generate answers
print("⚙️ Generating answers and saving to CSV...")
os.makedirs("outputs", exist_ok=True)
with open(output_path, "w", newline='', encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["Question", "Retrieved Context", "Generated Answer"])

    for q in tqdm(question_list[:150]):
        try:
            q_embed = embedder.encode(q, convert_to_tensor=True)
            D, I = index.search(q_embed.unsqueeze(0).cpu().numpy(), k=1)
            doc_id = int(I[0][0])
            context = doc_mapping[doc_id] if doc_id < len(doc_mapping) else "Context not found."

            prompt = f"Context: {context}\n\nQuestion: {q}\nAnswer:"
            result = rag_pipeline(prompt, **gen_args)[0]["generated_text"]
            answer = result.split("Answer:")[-1].strip()
            writer.writerow([q, context, answer])

        except Exception as e:
            print(f"❌ Error on question: {q[:50]}... | {e}")
            writer.writerow([q, "Error retrieving context", str(e)])

print(f"\n✅ All done. Saved to {output_path}")