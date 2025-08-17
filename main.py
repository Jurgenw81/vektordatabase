# Install needed packages:
# pip install faiss-cpu sentence-transformers

from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

# 1. Create an embedding model
model = SentenceTransformer('all-MiniLM-L6-v2')

# Example dataset
texts = [
    "I like flying gliders.",
    "Cryptocurrency investment strategies.",
    "Building a face-tracking turret.",
    "Sailing on the ocean."
]

# 2. Convert text to vectors
embeddings = model.encode(texts)
embeddings = np.array(embeddings).astype("float32")

# 3. Create a FAISS index (cosine similarity → normalize first)
faiss.normalize_L2(embeddings)
index = faiss.IndexFlatIP(embeddings.shape[1])  # IP = inner product (cosine)

# 4. Add vectors to index
index.add(embeddings)

# 5. Query with a new sentence
query = "How do I build a turret that follows faces?"
query_vec = model.encode([query]).astype("float32")
faiss.normalize_L2(query_vec)

# Search for top 2 results
D, I = index.search(query_vec, k=2)

print("Query:", query)
print("Results:")
for idx, score in zip(I[0], D[0]):
    print(f"{texts[idx]} (score={score:.4f})")
