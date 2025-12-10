import os
import json
from collections import Counter

import numpy as np
import matplotlib.pyplot as plt

# Paths
RES_PATH = os.path.join("data", "synthetic_raw", "resumes.jsonl")
OUT_DIR = os.path.join("outputs", "analysis")
os.makedirs(OUT_DIR, exist_ok=True)


def load_jsonl(path):
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            items.append(json.loads(line))
    return items


def plot_label_distribution():
    resumes = load_jsonl(RES_PATH)
    labels = [r.get("label", "unknown") for r in resumes]
    counts = Counter(labels)

    labels_order = ["positive", "partial", "negative"]
    values = [counts.get(l, 0) for l in labels_order]

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(labels_order, values)
    ax.set_ylabel("Number of Resumes")
    ax.set_title("Resume Label Distribution")
    for i, v in enumerate(values):
        ax.text(i, v + 5, str(v), ha="center", va="bottom", fontsize=9)
    plt.tight_layout()

    fig_path = os.path.join(OUT_DIR, "label_distribution.png")
    plt.savefig(fig_path, dpi=200)
    plt.close()
    print(f"Saved label distribution figure to {fig_path}")


def plot_strict_f1_comparison():
    # F1@k values taken from your advanced_eval.py (embeddings)
    # and baseline_tfidf.py (TF-IDF). If you re-run those scripts and
    # values change slightly, you can update these numbers.
    ks = [1, 3, 5, 10]

    # Sentence-embedding + FAISS (STRICT)
    emb_f1 = {
        1: 0.223,
        3: 0.399,
        5: 0.406,
        10: 0.367,
    }

    # TF-IDF cosine baseline (STRICT)
    tfidf_f1 = {
        1: 0.347,
        3: 0.578,
        5: 0.552,
        10: 0.435,
    }

    emb_vals = [emb_f1[k] for k in ks]
    tfidf_vals = [tfidf_f1[k] for k in ks]

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(ks, emb_vals, marker="o", label="Embeddings + FAISS")
    ax.plot(ks, tfidf_vals, marker="s", label="TF-IDF cosine")
    ax.set_xlabel("k")
    ax.set_ylabel("F1@k (Strict)")
    ax.set_title("Strict F1@k: TF-IDF vs Embedding Model")
    ax.set_xticks(ks)
    ax.legend()
    plt.tight_layout()

    fig_path = os.path.join(OUT_DIR, "strict_f1_comparison.png")
    plt.savefig(fig_path, dpi=200)
    plt.close()
    print(f"Saved strict F1 comparison figure to {fig_path}")


def plot_strict_ndcg_comparison():
    ks = [1, 3, 5, 10]

    # Embedding model nDCG (STRICT) from advanced_eval.py
    emb_ndcg = {
        1: 0.560,
        3: 0.486,
        5: 0.473,
        10: 0.565,
    }

    # TF-IDF nDCG (STRICT) from baseline_tfidf.py
    tfidf_ndcg = {
        1: 0.870,
        3: 0.725,
        5: 0.676,
        10: 0.746,
    }

    emb_vals = [emb_ndcg[k] for k in ks]
    tfidf_vals = [tfidf_ndcg[k] for k in ks]

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(ks, emb_vals, marker="o", label="Embeddings + FAISS")
    ax.plot(ks, tfidf_vals, marker="s", label="TF-IDF cosine")
    ax.set_xlabel("k")
    ax.set_ylabel("nDCG@k (Strict)")
    ax.set_title("Strict nDCG@k: TF-IDF vs Embedding Model")
    ax.set_xticks(ks)
    ax.legend()
    plt.tight_layout()

    fig_path = os.path.join(OUT_DIR, "strict_ndcg_comparison.png")
    plt.savefig(fig_path, dpi=200)
    plt.close()
    print(f"Saved strict nDCG comparison figure to {fig_path}")


def main():
    plot_label_distribution()
    plot_strict_f1_comparison()
    plot_strict_ndcg_comparison()


if __name__ == "__main__":
    main()
