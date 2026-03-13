# rag_generate_local.py

import faiss
import pickle
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from pathlib import Path
import os


# === Load Models ===
print("Loading embedding model...")
embedder = SentenceTransformer('all-MiniLM-L6-v2')

print("Loading Mistral model...")
tokenizer = AutoTokenizer.from_pretrained("mistralai/Mistral-7B-Instruct-v0.1")
model = AutoModelForCausalLM.from_pretrained(
    "mistralai/Mistral-7B-Instruct-v0.1",
    device_map="auto",
    torch_dtype=torch.float16
)
llm = pipeline("text-generation", model=model, tokenizer=tokenizer)

# === Load FAISS Index and Document Mapping ===
print("Loading FAISS index...")
faiss_index = faiss.read_index("data/faiss/wikipedia_index.faiss")

print("Loading document mapping...")
with open("data/faiss/doc_mapping.pkl", "rb") as f:
    doc_mapping = pickle.load(f)

# === Load Questions ===
print("Loading test questions...")
with open("experiments/questions_150.txt", "r", encoding="utf-8") as f:
    questions = [q.strip() for q in f.readlines() if q.strip()]

# === Define Retrieval + Generation Function ===
def retrieve_context(query, top_k=3):
    query_embedding = embedder.encode([query])
    scores, indices = faiss_index.search(query_embedding, top_k)
    context = "\n".join([doc_mapping[i] for i in indices[0]])
    return context

def generate_answer(context, question):
    prompt = f"""<s>[INST] <<SYS>>You are a helpful assistant that answers questions using only the provided context.<</SYS>>

Context:
{context}

Question:
{question}

Answer:
[/INST]"""
    result = llm(prompt, max_new_tokens=200, do_sample=True, temperature=0.7)
    answer = result[0]["generated_text"].split("Answer:")[-1].strip()
    return answer

# === Run Inference and Save ===
Path("outputs").mkdir(exist_ok=True)
output_file = "outputs/generated_answers_mistral.txt"

print("Generating answers...")
with open(output_file, "w", encoding="utf-8") as f_out:
    for idx, question in enumerate(questions, start=1):
        context = retrieve_context(question)
        answer = generate_answer(context, question)
        f_out.write(f"Q{idx}: {question}\nA: {answer}\n\n")
        print(f"Done Q{idx}")

print(f"\n✅ All answers saved to: {output_file}")
