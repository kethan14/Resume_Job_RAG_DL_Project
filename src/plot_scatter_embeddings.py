import os
import json
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

# ---- Paths (adapt if your structure is different) ----
JDS_PATH = os.path.join("data", "synthetic_raw", "jds.jsonl")
RESUMES_PATH = os.path.join("data", "synthetic_raw", "resumes.jsonl")
JD_EMBS_PATH = os.path.join("outputs", "embeddings", "jd_embs.npy")
RES_EMBS_PATH = os.path.join("outputs", "embeddings", "resume_embs.npy")
OUT_DIR = os.path.join("outputs", "analysis")

os.makedirs(OUT_DIR, exist_ok=True)


def load_jsonl(path):
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            items.append(json.loads(line))
    return items


def main():
    print("Loading metadata and embeddings...")

    # Load metadata
    jds = load_jsonl(JDS_PATH)
    resumes = load_jsonl(RESUMES_PATH)

    # Load embeddings
    jd_embs = np.load(JD_EMBS_PATH)      # shape: [num_jds, dim]
    res_embs = np.load(RES_EMBS_PATH)   # shape: [num_resumes, dim]

    assert len(jds) == jd_embs.shape[0], "Mismatch: #JDs vs jd_embs rows"
    assert len(resumes) == res_embs.shape[0], "Mismatch: #resumes vs resume_embs rows"

    # ------------------------------------------------------------------
    # Plot 1: Resumes in 2D PCA space colored by label (positive/partial/negative)
    # ------------------------------------------------------------------
    print("Running PCA on resume embeddings for label scatter plot...")
    pca_res = PCA(n_components=2, random_state=42)
    res_2d = pca_res.fit_transform(res_embs)

    labels = [r.get("label", "unknown") for r in resumes]
    label_to_color = {
        "positive": "tab:green",
        "partial": "tab:orange",
        "negative": "tab:red",
    }

    plt.figure(figsize=(8, 6))
    for lab in ["positive", "partial", "negative"]:
        idx = [i for i, l in enumerate(labels) if l == lab]
        if not idx:
            continue
        pts = res_2d[idx]
        plt.scatter(
            pts[:, 0],
            pts[:, 1],
            s=15,
            alpha=0.6,
            label=f"{lab} (n={len(idx)})",
            c=label_to_color.get(lab, "gray"),
        )

    plt.title("Resume Embeddings (PCA 2D) Colored by Match Label")
    plt.xlabel("PCA Component 1")
    plt.ylabel("PCA Component 2")
    plt.legend(loc="best", fontsize=8)
    plt.tight_layout()

    out_path1 = os.path.join(OUT_DIR, "embeddings_scatter_resumes_by_label.png")
    plt.savefig(out_path1, dpi=300)
    plt.close()
    print(f"Saved label scatter plot to: {out_path1}")

    # ------------------------------------------------------------------
    # Plot 2: JDs vs Resumes in shared 2D PCA space
    #         (concatenate, project together, then split)
    # ------------------------------------------------------------------
    print("Running PCA on combined JD + resume embeddings...")
    all_embs = np.vstack([jd_embs, res_embs])
    pca_all = PCA(n_components=2, random_state=42)
    all_2d = pca_all.fit_transform(all_embs)

    num_jds = jd_embs.shape[0]
    jd_2d = all_2d[:num_jds]
    res_2d_comb = all_2d[num_jds:]

    plt.figure(figsize=(8, 6))
    # Resumes as small dots
    plt.scatter(
        res_2d_comb[:, 0],
        res_2d_comb[:, 1],
        s=10,
        alpha=0.4,
        label="Resumes",
        c="tab:blue",
    )
    # JDs as larger X markers
    plt.scatter(
        jd_2d[:, 0],
        jd_2d[:, 1],
        s=60,
        alpha=0.9,
        label="Job Descriptions",
        c="tab:purple",
        marker="X",
        edgecolors="black",
        linewidths=0.5,
    )

    plt.title("JD vs Resume Embeddings (PCA 2D)")
    plt.xlabel("PCA Component 1")
    plt.ylabel("PCA Component 2")
    plt.legend(loc="best", fontsize=8)
    plt.tight_layout()

    out_path2 = os.path.join(OUT_DIR, "embeddings_scatter_jds_vs_resumes.png")
    plt.savefig(out_path2, dpi=300)
    plt.close()
    print(f"Saved JD vs resume scatter plot to: {out_path2}")

    print("Done.")


if __name__ == "__main__":
    main()
