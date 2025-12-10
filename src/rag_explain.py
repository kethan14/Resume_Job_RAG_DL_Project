import os
import json

import numpy as np
import faiss
import requests

# Paths
JDS_PATH = os.path.join("data", "synthetic_raw", "jds.jsonl")
RES_PATH = os.path.join("data", "synthetic_raw", "resumes.jsonl")
EMB_DIR = os.path.join("outputs", "embeddings")
INDEX_DIR = os.path.join("outputs", "indices")
OUT_PATH = os.path.join("outputs", "rag", "rag_explanations.json")

# How many JDs to generate explanations for
MAX_JDS = 50   


def load_jsonl(path):
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            items.append(json.loads(line))
    return items


def call_ollama(prompt: str, model: str = "llama3") -> str:
    url = "http://localhost:11434/api/generate"
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "num_predict": 600,
            "temperature": 0.3,
        },
    }
    resp = requests.post(url, json=payload, timeout=240)
    resp.raise_for_status()
    data = resp.json()
    return data.get("response", "")


def build_explanation_prompt(jd_text: str, jd_title: str, candidates: list) -> str:
    cand_block = ""
    for i, c in enumerate(candidates, start=1):
        cand_block += (
            f"\n[Candidate {i}] resume_id={c['resume_id']}, label={c['label']}, "
            f"faiss_score={c['score']:.3f}\n"
            f"RESUME SNIPPET:\n{c['snippet']}\n"
        )

    prompt = f"""
You are an expert technical recruiter.

You are given:
1) A job description (JD).
2) A set of candidate resumes retrieved by a semantic search index with similarity scores.

For EACH candidate:
- Assign a match level: HIGH, MEDIUM, or LOW.
- List 2–4 matched skills/experiences (bullet points).
- List 1–3 missing skills/gaps (bullet points).
- Give a 2–3 sentence explanation.
- State whether you AGREE or DISAGREE with its current rank.

JD Title: {jd_title}

JD TEXT:
{jd_text}

CANDIDATE RESUMES:
{cand_block}

Respond in this format:

Candidate 1:
- Match level: ...
- Matched skills:
  - ...
- Missing skills:
  - ...
- Explanation: ...
- Rank agreement: ...

Candidate 2:
...

Only output this analysis.
"""
    return prompt


def main():
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)

    # Load metadata
    jds = load_jsonl(JDS_PATH)
    resumes = load_jsonl(RES_PATH)

    # Load embeddings / index (cosine/IP index for retrieval)
    jd_embs = np.load(os.path.join(EMB_DIR, "jd_embs.npy")).astype("float32")
    index_ip = faiss.read_index(os.path.join(INDEX_DIR, "resumes_ip.faiss"))

    num_jds = min(MAX_JDS, len(jds))  # how many JDs we will actually explain

    print(f"Loaded {len(jds)} JDs and {len(resumes)} resumes.")
    print(f"Generating RAG explanations for up to {num_jds} JDs...")

    all_records = []
    k = 5  # top-k resumes per JD

    # Only loop over the first num_jds JDs
    for i, jd in enumerate(jds[:num_jds]):
        jd_id = jd["jd_id"]
        title = jd.get("title", "")
        text = jd["text"]

        print(f"\nProcessing JD {i+1}/{num_jds}: {jd_id} ({title})")

        q_emb = jd_embs[i : i + 1]
        D, I = index_ip.search(q_emb, k)

        candidates = []
        for rank, (score, idx) in enumerate(zip(D[0], I[0]), start=1):
            idx = int(idx)
            res = resumes[idx]
            snippet = res["text"][:500]
            candidates.append(
                {
                    "rank": rank,
                    "resume_id": res["resume_id"],
                    "jd_id_for_resume": res["jd_id"],
                    "label": res["label"],
                    "score": float(score),
                    "snippet": snippet,
                }
            )

        prompt = build_explanation_prompt(text, title, candidates)
        llm_output = call_ollama(prompt)

        record = {
            "jd_index": i,
            "jd_id": jd_id,
            "title": title,
            "domain": jd.get("domain", ""),
            "level": jd.get("level", ""),
            "retrieved_resumes": candidates,
            "llm_explanation": llm_output,
        }
        all_records.append(record)

    # Save all explanations as one JSON file
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(all_records, f, ensure_ascii=False, indent=2)

    print(f"\nSaved {len(all_records)} RAG explanations to {OUT_PATH}")

if __name__ == "__main__":
    main()
