from sentence_transformers import SentenceTransformer
import faiss
import pickle

# Paths
FAISS_INDEX_PATH = r"D:\ISR_Project\data\faiss\wikipedia_index.faiss"
MAPPING_PATH = r"D:\ISR_Project\data\faiss\doc_mapping.pkl"

# Load index and mapping
print("[+] Loading FAISS index...")
index = faiss.read_index(FAISS_INDEX_PATH)

print("[+] Loading document mapping...")
with open(MAPPING_PATH, 'rb') as f:
    documents = pickle.load(f)

# Load embedding model
model = SentenceTransformer('all-MiniLM-L6-v2')

# Ask query
query = input("Enter your question: ").strip()

# Embed query
query_vec = model.encode([query])

# Search top-3 matches
k = 3
_, indices = index.search(query_vec, k)

print("\n[✓] Top relevant passages:\n")
for idx in indices[0]:
    print(f"--- Passage #{idx+1} ---\n{documents[idx]}\n")
