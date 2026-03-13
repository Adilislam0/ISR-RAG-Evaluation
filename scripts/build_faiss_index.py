# scripts/build_faiss_index.py
import os
import faiss
import pickle
from sentence_transformers import SentenceTransformer
from langchain.text_splitter import RecursiveCharacterTextSplitter

# Config
corpus_dir = "data/wikipedia/raw"
index_dir = "data/faiss"
index_file = "wikipedia_index.faiss"
docs_file = "wikipedia_docs.pkl"

# Load model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Collect and split documents
text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
all_docs = []

for filename in os.listdir(corpus_dir):
    with open(os.path.join(corpus_dir, filename), "r", encoding="utf-8") as f:
        text = f.read()
        chunks = text_splitter.split_text(text)
        all_docs.extend(chunks)

# Embed
print(f"Embedding {len(all_docs)} documents...")
embeddings = model.encode(all_docs, show_progress_bar=True)

# Save FAISS index
dimension = embeddings[0].shape[0]
index = faiss.IndexFlatL2(dimension)
index.add(embeddings)

os.makedirs(index_dir, exist_ok=True)
faiss.write_index(index, os.path.join(index_dir, index_file))

# Save docs
with open(os.path.join(index_dir, docs_file), "wb") as f:
    pickle.dump(all_docs, f)

print(f"✅ FAISS index saved to: {index_file}")
