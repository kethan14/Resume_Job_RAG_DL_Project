import os
import json
import time
import csv
from collections import defaultdict

import numpy as np
import faiss
import matplotlib.pyplot as plt

# Paths
JDS_PATH = os.path.join("data", "synthetic_raw", "jds.jsonl")
RES_PATH = os.path.join("data", "synthetic_raw", "resumes.jsonl")
EMB_DIR = os.path.join("outputs", "embeddings")
INDEX_DIR = os.path.join("outputs", "indices")
OUT_DIR = os.path.join("outputs", "analysis")

os.makedirs(OUT_DIR, exist_ok=True)


def load_jsonl(path):
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            items.append(json.loads(line))
    return items


def build_relevance(resumes, mode="relaxed"):
    """
    Build mapping jd_id -> set(resume_idx) of relevant resumes.

    mode = 'strict'  -> only label == 'positive'
    mode = 'relaxed' -> label in {'positive', 'partial'}
    """
    rel = defaultdict(set)
    for idx, r in enumerate(resumes):
        jd_id = r["jd_id"]
        label = r.get("label", "unknown")
        if mode == "strict":
            if label == "positive":
                rel[jd_id].add(idx)
        else:  # relaxed
            if label in {"positive", "partial"}:
                rel[jd_id].add(idx)
    return rel


def precision_recall_f1_at_k(relevant_set, retrieved):
    k = len(retrieved)
    if k == 0:
        return 0.0, 0.0, 0.0

    rel_set = set(relevant_set)
    if not rel_set:
        return 0.0, 0.0, 0.0

    hits = sum(1 for idx in retrieved if idx in rel_set)
    precision = hits / k
    recall = hits / len(rel_set)
    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)
    return precision, recall, f1


def build_vanilla_cosine_index(res_embs):
    """
    Precompute L2-normalized resume embeddings for cosine similarity.
    """
    norms = np.linalg.norm(res_embs, axis=1, keepdims=True) + 1e-8
    return res_embs / norms


def vanilla_cosine_search(jd_emb, res_norm, top_k):
    """
    Return top_k resume indices and scores using vanilla cosine similarity.
    """
    q = jd_emb / (np.linalg.norm(jd_emb) + 1e-8)
    scores = res_norm @ q  # shape (num_resumes,)
    # Get top_k indices
    if top_k >= len(scores):
        top_idx = np.argsort(scores)[::-1]
    else:
        top_idx = np.argpartition(-scores, top_k - 1)[:top_k]
        top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]
    top_scores = scores[top_idx]
    return top_idx, top_scores


def main():
    # -----------------------------
    # Load data + embeddings/indexes
    # -----------------------------
    jds = load_jsonl(JDS_PATH)
    resumes = load_jsonl(RES_PATH)

    jd_embs = np.load(os.path.join(EMB_DIR, "jd_embs.npy")).astype("float32")
    res_embs = np.load(os.path.join(EMB_DIR, "resume_embs.npy")).astype("float32")

    index_l2 = faiss.read_index(os.path.join(INDEX_DIR, "resumes_l2.faiss"))
    index_ip = faiss.read_index(os.path.join(INDEX_DIR, "resumes_ip.faiss"))

    res_norm = build_vanilla_cosine_index(res_embs)

    # Relevance mapping (RELAXED: positive + partial relevant)
    rel_relaxed = build_relevance(resumes, mode="relaxed")

    k = 5  # top-k
    jd_ids = [jd["jd_id"] for jd in jds]
    num_jds = len(jds)

    # For metrics table and timing
    metrics_rows = []  # per JD per method
    time_sums = {"FAISS_Cosine": 0.0, "FAISS_L2": 0.0, "Vanilla_Cosine": 0.0}
    times_per_jd = {jd_id: {} for jd_id in jd_ids}

    # For sample output (first few JDs)
    sample_jd_count = 4
    sample_outputs = []

    for i, jd in enumerate(jds):
        jd_id = jd["jd_id"]
        jd_title = jd.get("title", "")
        jd_text = jd["text"]
        q_emb = jd_embs[i : i + 1]  # shape (1, d)
        relevant_idxs = rel_relaxed.get(jd_id, set())

        # ---------------- FAISS Cosine (IP) ----------------
        t0 = time.perf_counter()
        D_ip, I_ip = index_ip.search(q_emb, k)
        t1 = time.perf_counter()
        time_ip = t1 - t0
        time_sums["FAISS_Cosine"] += time_ip
        times_per_jd[jd_id]["FAISS_Cosine"] = time_ip

        ip_indices = list(I_ip[0])
        p_ip, r_ip, f1_ip = precision_recall_f1_at_k(relevant_idxs, ip_indices)
        metrics_rows.append([
            jd_id,
            "FAISS Cosine",
            p_ip,
            r_ip,
            f1_ip
        ])

        # ---------------- FAISS L2 ----------------
        t0 = time.perf_counter()
        D_l2, I_l2 = index_l2.search(q_emb, k)
        t1 = time.perf_counter()
        time_l2 = t1 - t0
        time_sums["FAISS_L2"] += time_l2
        times_per_jd[jd_id]["FAISS_L2"] = time_l2

        l2_indices = list(I_l2[0])
        p_l2, r_l2, f1_l2 = precision_recall_f1_at_k(relevant_idxs, l2_indices)
        metrics_rows.append([
            jd_id,
            "FAISS L2",
            p_l2,
            r_l2,
            f1_l2
        ])

        # ---------------- Vanilla Cosine ----------------
        t0 = time.perf_counter()
        cos_indices, cos_scores = vanilla_cosine_search(jd_embs[i], res_norm, k)
        t1 = time.perf_counter()
        time_cos = t1 - t0
        time_sums["Vanilla_Cosine"] += time_cos
        times_per_jd[jd_id]["Vanilla_Cosine"] = time_cos

        cos_indices = list(cos_indices)
        p_cos, r_cos, f1_cos = precision_recall_f1_at_k(relevant_idxs, cos_indices)
        metrics_rows.append([
            jd_id,
            "Vanilla Cosine",
            p_cos,
            r_cos,
            f1_cos
        ])

        # ---------------- Sample output text for first few JDs ----------------
        if i < sample_jd_count:
            def format_ranking(title, indices, scores=None, is_distance=False):
                lines = [f"{title}:"]
                for rank, idx in enumerate(indices, start=1):
                    res = resumes[idx]
                    rid = res["resume_id"]
                    if scores is not None:
                        s = scores[rank-1]
                        label = res["label"]
                        if is_distance:
                            lines.append(f"{rank}. {rid} (label={label}) - Distance: {s:.4f}")
                        else:
                            lines.append(f"{rank}. {rid} (label={label}) - Score: {s:.4f}")
                    else:
                        label = res["label"]
                        lines.append(f"{rank}. {rid} (label={label})")
                return "\n".join(lines)

            ip_scores = D_ip[0]
            l2_scores = D_l2[0]

            block = []
            block.append(f"Job ID: {jd_id}")
            block.append(f"Job Title: {jd_title}")
            block.append("\nJD Snippet:\n" + jd_text[:600] + "\n")

            block.append(format_ranking("Vanilla Cosine Similarity", cos_indices, cos_scores, is_distance=False))
            block.append("")
            block.append(format_ranking("FAISS Cosine Similarity (Inner Product)", ip_indices, ip_scores, is_distance=False))
            block.append("")
            block.append(format_ranking("FAISS L2 Distance (Lower is Better)", l2_indices, l2_scores, is_distance=True))
            block.append("\n" + "=" * 80 + "\n")

            sample_outputs.append("\n".join(block))

    # ---------------- Save metrics table (like Figure 3) ----------------
    metrics_path = os.path.join(OUT_DIR, "jd_resume_matching_metrics.csv")
    with open(metrics_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["JD Name", "Method", "Precision@5", "Recall@5", "F1@5"])
        for row in metrics_rows:
            writer.writerow(row)

    print(f"\nSaved JD-level metrics to {metrics_path}")

    # ---------------- Save sample output rankings (like Figure 4) ----------------
    sample_path = os.path.join(OUT_DIR, "method_rankings_samples.txt")
    with open(sample_path, "w", encoding="utf-8") as f:
        for block in sample_outputs:
            f.write(block)

    print(f"Saved sample rankings for first {sample_jd_count} JDs to {sample_path}")

    # ---------------- Average time per JD per method ----------------
    avg_times = {m: time_sums[m] / num_jds for m in time_sums}
    print("\nAverage time per JD:")
    for m, t in avg_times.items():
        print(f"  {m}: {t:.6f} seconds")

    # ---------- Figure 1: per-JD times for first 4 JDs (optional) ----------
    sample_jds = jd_ids[:4]
    methods = ["FAISS_Cosine", "FAISS_L2", "Vanilla_Cosine"]
    pretty_names = ["FAISS Cosine", "FAISS L2", "Vanilla Cosine"]

    x = np.arange(len(sample_jds))
    width = 0.25

    fig, ax = plt.subplots(figsize=(8, 5))
    for i, (m, label) in enumerate(zip(methods, pretty_names)):
        bar_vals = [times_per_jd[jd][m] for jd in sample_jds]
        ax.bar(x + i * width, bar_vals, width, label=label)

    ax.set_xticks(x + width)
    ax.set_xticklabels(sample_jds, rotation=45, ha="right")
    ax.set_ylabel("Time Taken (seconds)")
    ax.set_xlabel("Job Description (JD)")
    ax.set_title("Time per JD per Method (first 4 JDs)")
    ax.legend()
    plt.tight_layout()

    fig_path = os.path.join(OUT_DIR, "time_per_jd_first4.png")
    plt.savefig(fig_path, dpi=200)
    plt.close()

    print(f"Saved per-JD time figure to {fig_path}")

    # ---------- Figure 2: overall average time per method (use this in report) ----------
    fig2, ax2 = plt.subplots(figsize=(6, 4))
    method_order = ["FAISS_Cosine", "FAISS_L2", "Vanilla_Cosine"]
    labels = ["FAISS Cosine", "FAISS L2", "Vanilla Cosine"]
    heights = [avg_times[m] for m in method_order]

    ax2.bar(labels, heights)
    ax2.set_ylabel("Average Time per JD (seconds)")
    ax2.set_title("Overall Average Retrieval Time per Method")
    plt.tight_layout()

    fig2_path = os.path.join(OUT_DIR, "overall_avg_time_per_method.png")
    plt.savefig(fig2_path, dpi=200)
    plt.close()

    print(f"Saved overall average time figure to {fig2_path}")


if __name__ == "__main__":
    main()
