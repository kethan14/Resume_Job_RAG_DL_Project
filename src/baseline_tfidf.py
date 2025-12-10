import os
import json
from collections import defaultdict

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

JDS_PATH = os.path.join("data", "synthetic_raw", "jds.jsonl")
RES_PATH = os.path.join("data", "synthetic_raw", "resumes.jsonl")


def load_jsonl(path):
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            items.append(json.loads(line))
    return items


def build_relevance(resumes, mode="strict"):
    """
    jd_id -> set(resume_idx) of relevant resumes.
    strict:   only label == 'positive'
    relaxed:  label in {'positive', 'partial'}
    """
    rel = defaultdict(set)
    for idx, r in enumerate(resumes):
        jd_id = r["jd_id"]
        label = r.get("label", "unknown")
        if mode == "strict":
            if label == "positive":
                rel[jd_id].add(idx)
        else:
            if label in {"positive", "partial"}:
                rel[jd_id].add(idx)
    return rel


def precision_recall_f1_at_k(relevant, retrieved):
    rel_set = set(relevant)
    if not rel_set or not retrieved:
        return 0.0, 0.0, 0.0
    hits = sum(1 for i in retrieved if i in rel_set)
    precision = hits / len(retrieved)
    recall = hits / len(rel_set)
    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)
    return precision, recall, f1


def rr_at_k(relevant, retrieved):
    rel_set = set(relevant)
    for rank, idx in enumerate(retrieved, start=1):
        if idx in rel_set:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(relevant, retrieved, k):
    rel_set = set(relevant)
    if not rel_set:
        return 0.0

    dcg = 0.0
    for rank, idx in enumerate(retrieved[:k], start=1):
        if idx in rel_set:
            dcg += 1.0 / np.log2(rank + 1)

    ideal_hits = min(len(rel_set), k)
    idcg = sum(1.0 / np.log2(r + 1) for r in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def main():
    jds = load_jsonl(JDS_PATH)
    resumes = load_jsonl(RES_PATH)

    jd_texts = [jd["text"] for jd in jds]
    res_texts = [r["text"] for r in resumes]

    print(f"Loaded {len(jds)} JDs and {len(resumes)} resumes.")
    print("Building TF-IDF vectors...")

    # Fit TF-IDF on all texts so they share a vocabulary
    corpus = res_texts + jd_texts
    vectorizer = TfidfVectorizer(stop_words="english", max_features=20000)
    X = vectorizer.fit_transform(corpus)

    num_res = len(resumes)
    res_matrix = X[:num_res]          # (R, d)
    jd_matrix = X[num_res:]           # (J, d)

    # By default TF-IDF uses L2 norm, so dot product = cosine similarity
    strict_rel = build_relevance(resumes, mode="strict")
    relaxed_rel = build_relevance(resumes, mode="relaxed")

    ks = (1, 3, 5, 10)
    results = {
        "strict": {k: {"P": [], "R": [], "F1": [], "nDCG": []} for k in ks},
        "relaxed": {k: {"P": [], "R": [], "F1": [], "nDCG": []} for k in ks},
        "strict_MRR": [],
        "relaxed_MRR": [],
    }

    for j_idx, jd in enumerate(jds):
        jd_id = jd["jd_id"]
        q = jd_matrix[j_idx]                 # (1, d) CSR
        sims = (res_matrix @ q.T).toarray().ravel()  # dot product => cosine

        # sort descending
        max_k = max(ks)
        top_idx = np.argsort(-sims)[:max_k]
        retrieved = list(top_idx)

        rel_s = list(strict_rel.get(jd_id, []))
        rel_r = list(relaxed_rel.get(jd_id, []))

        if not rel_s and not rel_r:
            continue

        if rel_s:
            results["strict_MRR"].append(rr_at_k(rel_s, retrieved))
        if rel_r:
            results["relaxed_MRR"].append(rr_at_k(rel_r, retrieved))

        for k in ks:
            top_k = retrieved[:k]

            if rel_s:
                p, r, f1 = precision_recall_f1_at_k(rel_s, top_k)
                ndcg = ndcg_at_k(rel_s, retrieved, k)
                results["strict"][k]["P"].append(p)
                results["strict"][k]["R"].append(r)
                results["strict"][k]["F1"].append(f1)
                results["strict"][k]["nDCG"].append(ndcg)

            if rel_r:
                p, r, f1 = precision_recall_f1_at_k(rel_r, top_k)
                ndcg = ndcg_at_k(rel_r, retrieved, k)
                results["relaxed"][k]["P"].append(p)
                results["relaxed"][k]["R"].append(r)
                results["relaxed"][k]["F1"].append(f1)
                results["relaxed"][k]["nDCG"].append(ndcg)

    def summarize(name, res):
        print(f"\n=== {name} ===")
        for k in ks:
            P = np.mean(res[k]["P"]) if res[k]["P"] else 0.0
            R = np.mean(res[k]["R"]) if res[k]["R"] else 0.0
            F1 = np.mean(res[k]["F1"]) if res[k]["F1"] else 0.0
            nDCG = np.mean(res[k]["nDCG"]) if res[k]["nDCG"] else 0.0
            print(f"k = {k}: P={P:.3f}, R={R:.3f}, F1={F1:.3f}, nDCG={nDCG:.3f}")

    summarize("TF-IDF STRICT (positive only)", results["strict"])
    if results["strict_MRR"]:
        print(f"TF-IDF STRICT MRR: {np.mean(results['strict_MRR']):.3f}")

    summarize("TF-IDF RELAXED (positive + partial)", results["relaxed"])
    if results["relaxed_MRR"]:
        print(f"TF-IDF RELAXED MRR: {np.mean(results['relaxed_MRR']):.3f}")


if __name__ == "__main__":
    main()
