import os
import json
from collections import defaultdict
import numpy as np
import faiss

EMB_DIR = os.path.join("outputs", "embeddings")
INDEX_DIR = os.path.join("outputs", "indices")
JDS_PATH = os.path.join("data", "synthetic_raw", "jds.jsonl")
RES_PATH = os.path.join("data", "synthetic_raw", "resumes.jsonl")


def load_jsonl(path: str):
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            items.append(json.loads(line))
    return items


def build_relevance_maps(resumes):
    """
    Returns:
      strict_rel[jd_id]  = set of resume indices with label == 'positive'
      relaxed_rel[jd_id] = set of resume indices with label in {'positive','partial'}
    Assumes resumes are in the same order as resume_embs.npy.
    """
    strict_rel = defaultdict(set)
    relaxed_rel = defaultdict(set)

    for idx, r in enumerate(resumes):
        jd_id = r["jd_id"]
        label = r.get("label", "unknown")
        if label == "positive":
            strict_rel[jd_id].add(idx)
            relaxed_rel[jd_id].add(idx)
        elif label == "partial":
            relaxed_rel[jd_id].add(idx)
        # negatives not added

    return strict_rel, relaxed_rel


def precision_recall_f1_at_k(relevant, retrieved):
    rel_set = set(relevant)
    if not rel_set:
        return 0.0, 0.0, 0.0

    hit = sum(1 for idx in retrieved if idx in rel_set)
    precision = hit / len(retrieved) if retrieved else 0.0
    recall = hit / len(rel_set)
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

    # Ideal DCG: all relevant items ranked at top
    ideal_hits = min(len(rel_set), k)
    idcg = sum(1.0 / np.log2(r + 1) for r in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def evaluate(jds, resumes, jd_embs, res_index, strict_rel, relaxed_rel, ks=(1, 3, 5, 10)):
    jd_id_to_idx = {jd["jd_id"]: i for i, jd in enumerate(jds)}

    # For reproducibility, evaluate in JD order
    jd_ids = [jd["jd_id"] for jd in jds]

    results = {
        "strict": {k: {"P": [], "R": [], "F1": [], "nDCG": []} for k in ks},
        "relaxed": {k: {"P": [], "R": [], "F1": [], "nDCG": []} for k in ks},
        "strict_MRR": [],
        "relaxed_MRR": [],
    }

    for jd_id in jd_ids:
        q_idx = jd_id_to_idx[jd_id]
        q_emb = jd_embs[q_idx : q_idx + 1]  # shape (1, d)
        D, I = res_index.search(q_emb, max(ks))
        retrieved = list(I[0])

        # Strict relevance
        rel_strict = list(strict_rel.get(jd_id, []))
        rel_relaxed = list(relaxed_rel.get(jd_id, []))

        # If no relevant items at all, skip JD from averaging
        if not rel_strict and not rel_relaxed:
            continue

        # MRR
        if rel_strict:
            results["strict_MRR"].append(rr_at_k(rel_strict, retrieved))
        if rel_relaxed:
            results["relaxed_MRR"].append(rr_at_k(rel_relaxed, retrieved))

        for k in ks:
            top_k = retrieved[:k]

            # Strict metrics
            if rel_strict:
                p, r, f1 = precision_recall_f1_at_k(rel_strict, top_k)
                ndcg = ndcg_at_k(rel_strict, retrieved, k)
                results["strict"][k]["P"].append(p)
                results["strict"][k]["R"].append(r)
                results["strict"][k]["F1"].append(f1)
                results["strict"][k]["nDCG"].append(ndcg)

            # Relaxed metrics
            if rel_relaxed:
                p, r, f1 = precision_recall_f1_at_k(rel_relaxed, top_k)
                ndcg = ndcg_at_k(rel_relaxed, retrieved, k)
                results["relaxed"][k]["P"].append(p)
                results["relaxed"][k]["R"].append(r)
                results["relaxed"][k]["F1"].append(f1)
                results["relaxed"][k]["nDCG"].append(ndcg)

    return results


def print_results(name, res, ks=(1, 3, 5, 10)):
    print(f"\n=== {name} ===")
    for k in ks:
        P = np.mean(res[k]["P"]) if res[k]["P"] else 0.0
        R = np.mean(res[k]["R"]) if res[k]["R"] else 0.0
        F1 = np.mean(res[k]["F1"]) if res[k]["F1"] else 0.0
        nDCG = np.mean(res[k]["nDCG"]) if res[k]["nDCG"] else 0.0
        print(f"k = {k}: P={P:.3f}, R={R:.3f}, F1={F1:.3f}, nDCG={nDCG:.3f}")


def main():
    # Load data and embeddings
    jds = load_jsonl(JDS_PATH)
    resumes = load_jsonl(RES_PATH)

    jd_embs = np.load(os.path.join(EMB_DIR, "jd_embs.npy")).astype("float32")
    res_embs = np.load(os.path.join(EMB_DIR, "resume_embs.npy")).astype("float32")

    # L2 index (same as your main eval script)
    d = res_embs.shape[1]
    index_l2 = faiss.IndexFlatL2(d)
    index_l2.add(res_embs)

    strict_rel, relaxed_rel = build_relevance_maps(resumes)

    ks = (1, 3, 5, 10)
    results = evaluate(jds, resumes, jd_embs, index_l2, strict_rel, relaxed_rel, ks=ks)


    print_results("STRICT (only positive relevant)", results["strict"], ks)
    if results["strict_MRR"]:
        print(f"STRICT MRR: {np.mean(results['strict_MRR']):.3f}")

    print_results("RELAXED (positive + partial relevant)", results["relaxed"], ks)
    if results["relaxed_MRR"]:
        print(f"RELAXED MRR: {np.mean(results['relaxed_MRR']):.3f}")


if __name__ == "__main__":
    main()
