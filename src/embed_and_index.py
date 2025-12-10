import os
import json
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

JDS_PATH = os.path.join("data", "synthetic_raw", "jds.jsonl")
RES_PATH = os.path.join("data", "synthetic_raw", "resumes.jsonl")

EMB_DIR = os.path.join("outputs", "embeddings")
INDEX_DIR = os.path.join("outputs", "indices")


def load_jsonl(path):
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            items.append(json.loads(line))
    return items


def save_jsonl(records, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")


def main():
    os.makedirs(EMB_DIR, exist_ok=True)
    os.makedirs(INDEX_DIR, exist_ok=True)

    print("Loading JDs and resumes...")
    jds = load_jsonl(JDS_PATH)
    resumes = load_jsonl(RES_PATH)
    print(f"Loaded {len(jds)} JDs and {len(resumes)} resumes.")

    # Load embedding model
    print("Loading embedding model (all-MiniLM-L6-v2)...")
    model = SentenceTransformer("all-MiniLM-L6-v2")

    # ----- Embed resumes -----
    res_texts = [r["text"] for r in resumes]
    print("Embedding resumes...")
    res_embs = model.encode(res_texts, show_progress_bar=True, normalize_embeddings=True)
    res_embs = res_embs.astype("float32")

    np.save(os.path.join(EMB_DIR, "resume_embs.npy"), res_embs)
    save_jsonl(resumes, os.path.join(EMB_DIR, "resume_meta.jsonl"))
    print("Saved resume embeddings and metadata.")

    # ----- Embed JDs -----
    jd_texts = [j["text"] for j in jds]
    print("Embedding JDs...")
    jd_embs = model.encode(jd_texts, show_progress_bar=True, normalize_embeddings=True)
    jd_embs = jd_embs.astype("float32")

    np.save(os.path.join(EMB_DIR, "jd_embs.npy"), jd_embs)
    save_jsonl(jds, os.path.join(EMB_DIR, "jd_meta.jsonl"))
    print("Saved JD embeddings and metadata.")

    dim = res_embs.shape[1]
    print(f"Embedding dimension: {dim}")

    # ----- Build FAISS L2 index -----
    print("Building FAISS L2 index...")
    index_l2 = faiss.IndexFlatL2(dim)
    index_l2.add(res_embs)
    faiss.write_index(index_l2, os.path.join(INDEX_DIR, "resumes_l2.faiss"))
    print("Saved L2 index.")

    # ----- Build FAISS cosine (inner product) index -----
    print("Building FAISS cosine (inner product) index...")
    index_ip = faiss.IndexFlatIP(dim)
    index_ip.add(res_embs)
    faiss.write_index(index_ip, os.path.join(INDEX_DIR, "resumes_ip.faiss"))
    print("Saved cosine (IP) index.")

    # ----- Quick test retrieval for the first JD -----
    print("\nRunning a quick retrieval test for the first JD (cosine/IP)...")
    jd_embs = jd_embs  # already computed
    jd0_emb = jd_embs[0:1]  # shape (1, dim)
    D, I = index_ip.search(jd0_emb, k=5)

    print("Top-5 resume candidates (inner product):")
    for rank, (score, idx) in enumerate(zip(D[0], I[0]), start=1):
        res = resumes[int(idx)]
        print(
            f"Rank {rank}: resume_id={res['resume_id']}, "
            f"jd_id={res['jd_id']}, label={res['label']}, score={score:.4f}"
        )

    print("\nEmbedding + FAISS index building completed.")


if __name__ == "__main__":
    main()
