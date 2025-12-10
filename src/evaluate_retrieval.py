import os
import json
import numpy as np
import faiss

EMB_DIR = os.path.join("outputs", "embeddings")
INDEX_DIR = os.path.join("outputs", "indices")


def load_jsonl(path):
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            items.append(json.loads(line))
    return items


def compute_p_r_f_at5(jds, resumes, jd_embs, index, k=5):
    # Build lookup: jd_id -> set of relevant resume_ids
    relevant = {}
    for r in resumes:
        if r["label"] in ["positive", "partial"]:
            relevant.setdefault(r["jd_id"], set()).add(r["resume_id"])

    total_p, total_r, total_f1, count = 0.0, 0.0, 0.0, 0

    for jd_idx, jd in enumerate(jds):
        jd_id = jd["jd_id"]
        true_set = relevant.get(jd_id, set())
        if not true_set:
            # No labeled relevant resumes for this JD, skip
            continue

        q_emb = jd_embs[jd_idx : jd_idx + 1]  # shape (1, dim)
        D, I = index.search(q_emb, k)

        # Map indices back to resume_ids
        top_resume_ids = [resumes[int(i)]["resume_id"] for i in I[0]]

        hit = len(true_set.intersection(top_resume_ids))
        prec = hit / k
        rec = hit / len(true_set)
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

        total_p += prec
        total_r += rec
        total_f1 += f1
        count += 1

    if count == 0:
        return 0.0, 0.0, 0.0

    return total_p / count, total_r / count, total_f1 / count


def main():
    # Load metadata + embeddings
    jd_meta = load_jsonl(os.path.join(EMB_DIR, "jd_meta.jsonl"))
    res_meta = load_jsonl(os.path.join(EMB_DIR, "resume_meta.jsonl"))

    jd_embs = np.load(os.path.join(EMB_DIR, "jd_embs.npy")).astype("float32")

    # Load both indices
    index_l2 = faiss.read_index(os.path.join(INDEX_DIR, "resumes_l2.faiss"))
    index_ip = faiss.read_index(os.path.join(INDEX_DIR, "resumes_ip.faiss"))

    print(f"Evaluating retrieval with top-5 resumes per JD...\n")

    for name, index in [("L2", index_l2), ("Cosine/IP", index_ip)]:
        p, r, f1 = compute_p_r_f_at5(jd_meta, res_meta, jd_embs, index, k=5)
        print(f"Index type: {name}")
        print(f"  Precision@5 = {p:.3f}")
        print(f"  Recall@5    = {r:.3f}")
        print(f"  F1@5        = {f1:.3f}\n")


if __name__ == "__main__":
    main()
