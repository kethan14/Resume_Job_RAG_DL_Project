import sys
import numpy as np
import pandas as pd
import faiss
from sentence_transformers import SentenceTransformer

print("Python:", sys.version)
print("NumPy:", np.__version__)
print("Pandas:", pd.__version__)

# Test FAISS
d = 4
index = faiss.IndexFlatL2(d)
print("FAISS index created of dim:", d)

# Test embeddings
model = SentenceTransformer("all-MiniLM-L6-v2")
emb = model.encode(["Hello resume matching"], normalize_embeddings=True)
print("Embedding shape:", emb.shape)
print("Setup OK!")
