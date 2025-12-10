import os
import json
from typing import List, Dict

import numpy as np
import faiss
import streamlit as st
import requests
from sentence_transformers import SentenceTransformer

# ---------- Paths ----------
DATA_DIR = os.path.join("data", "synthetic_raw")
EMB_DIR = os.path.join("outputs", "embeddings")
INDEX_DIR = os.path.join("outputs", "indices")

JDS_PATH = os.path.join(DATA_DIR, "jds.jsonl")
RES_PATH = os.path.join(DATA_DIR, "resumes.jsonl")
JD_EMBS_PATH = os.path.join(EMB_DIR, "jd_embs.npy")
INDEX_IP_PATH = os.path.join(INDEX_DIR, "resumes_ip.faiss")


# ---------- Utility functions ----------
def load_jsonl(path: str) -> List[Dict]:
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            items.append(json.loads(line))
    return items


@st.cache_resource
def load_resources():
    """
    Load model, data, embeddings, and FAISS index once and cache them.
    """
    # Sentence-transformer model (same as used in embed_and_index.py)
    model = SentenceTransformer("all-MiniLM-L6-v2")

    # Data
    jds = load_jsonl(JDS_PATH)
    resumes = load_jsonl(RES_PATH)

    # Precomputed JD embeddings (normalized float32)
    jd_embs = np.load(JD_EMBS_PATH).astype("float32")

    # FAISS index (cosine/IP)
    index_ip = faiss.read_index(INDEX_IP_PATH)

    return model, jds, resumes, jd_embs, index_ip


def call_ollama(prompt: str, model_name: str = "llama3") -> str:
    """
    Call local Ollama LLM to generate an explanation.
    Make sure `ollama serve` is running.
    """
    url = "http://localhost:11434/api/generate"
    payload = {
        "model": model_name,
        "prompt": prompt,
        "stream": False,
        "options": {
            "num_predict": 600,
            "temperature": 0.3,
        },
    }
    try:
        resp = requests.post(url, json=payload, timeout=240)
        resp.raise_for_status()
        data = resp.json()
        return data.get("response", "").strip()
    except Exception as e:
        return f"Error calling Ollama: {e}"


def build_explanation_prompt(jd_title: str, jd_text: str, candidates: List[Dict]) -> str:
    """
    Build a concise prompt for explaining retrieved resumes.
    """
    cand_block = ""
    for i, c in enumerate(candidates, start=1):
        cand_block += (
            f"\n[Candidate {i}] resume_id={c['resume_id']}, label={c['label']}, "
            f"score={c['score']:.3f}\n"
            f"RESUME SNIPPET:\n{c['snippet']}\n"
        )

    prompt = f"""
You are an expert technical recruiter.

You are given:
1) A job description.
2) Top candidate resumes retrieved by a semantic search index.

For EACH candidate:
- Assign a match level: HIGH, MEDIUM, or LOW.
- List a few matched skills/experiences.
- List a few missing skills or gaps.
- Give a short explanation (2–3 sentences).
- Say whether you AGREE or DISAGREE with its current rank.

Job title: {jd_title}

Job description:
{jd_text}

Candidate resumes:
{cand_block}

Now provide your analysis in a clear, markdown-friendly format.
"""
    return prompt


# ---------- Streamlit app ----------
def main():
    st.set_page_config(page_title="Resume–Job Matching Demo", layout="wide")
    st.title("Intelligent Resume–Job Matching (Demo)")

    st.write(
        "This app uses sentence-transformer embeddings, a FAISS index, "
        "and an optional local LLM (Ollama) to match resumes to job descriptions."
    )

    model, jds, resumes, jd_embs, index_ip = load_resources()

    # Sidebar controls
    st.sidebar.header("Search Settings")
    mode = st.sidebar.radio("Input mode", ["Existing JD", "Custom JD text"])
    top_k = st.sidebar.slider("Top-k resumes", 1, 10, 5)
    do_explain = st.sidebar.checkbox("Generate LLM explanation (slower)", value=False)

    # Map JD id -> index
    jd_id_to_idx = {jd["jd_id"]: i for i, jd in enumerate(jds)}

    # ---------- Input section ----------
    if mode == "Existing JD":
        options = [
            f"{jd['jd_id']} | {jd.get('title', '')}"
            for jd in jds
        ]
        selected = st.selectbox("Select a job description", options)
        if selected:
            selected_id = selected.split(" | ")[0]
            jd_idx = jd_id_to_idx[selected_id]
            jd_obj = jds[jd_idx]
            jd_text = jd_obj["text"]
            jd_title = jd_obj.get("title", jd_obj["jd_id"])
            q_emb = jd_embs[jd_idx : jd_idx + 1]  # (1, d) float32

            st.subheader("Selected Job Description")
            st.markdown(jd_text)
    else:
        jd_title = st.text_input("Job title", value="Custom Job Description")
        jd_text = st.text_area("Paste job description text here", height=250)
        q_emb = None
        if jd_text.strip():
            # Compute embedding on the fly
            q_emb = model.encode(
                [jd_text],
                normalize_embeddings=True,
                convert_to_numpy=True,
            ).astype("float32")

    # ---------- Run search ----------
    if st.button("Search resumes"):
        if mode == "Custom JD text" and (q_emb is None or not jd_text.strip()):
            st.warning("Please paste a job description first.")
            return

        with st.spinner("Retrieving top resumes..."):
            D, I = index_ip.search(q_emb, top_k)

        indices = I[0]
        scores = D[0]

        results = []
        for rank, (idx, score) in enumerate(zip(indices, scores), start=1):
            idx = int(idx)
            res = resumes[idx]
            results.append(
                {
                    "rank": rank,
                    "resume_id": res["resume_id"],
                    "label": res.get("label", "unknown"),
                    "jd_id_for_resume": res.get("jd_id", ""),
                    "score": float(score),
                    "snippet": res["text"][:500],
                }
            )

        st.subheader("Top Resume Matches")
        for r in results:
            st.markdown(
                f"**Rank {r['rank']} – {r['resume_id']}**  "
                f"(label = `{r['label']}`, original_jd = `{r['jd_id_for_resume']}`, "
                f"score = {r['score']:.3f})"
            )
            st.markdown(f"> {r['snippet']}…")
            st.markdown("---")

        # ---------- Optional LLM explanation ----------
        if do_explain:
            with st.spinner("Calling local LLM for explanation..."):
                prompt = build_explanation_prompt(jd_title, jd_text, results)
                explanation = call_ollama(prompt)

            st.subheader("LLM Explanation of Matches")
            st.markdown(explanation)


if __name__ == "__main__":
    main()
