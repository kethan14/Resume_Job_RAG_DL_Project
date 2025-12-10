# Intelligent Resume–Job Matching Using LLMs and RAG

This project implements an end-to-end **resume to job description (JD) matching system** using:

- A **synthetic dataset** of AI and ML job descriptions and resumes  
- **Sentence embeddings** with `all-MiniLM-L6-v2`  
- **FAISS** for fast similarity search  
- A **TF-IDF cosine baseline**  
- A **RAG-style explanation layer** using a local **Llama** model  
- A small **Streamlit web app** for interactive demo

The goal is to treat a JD as a query and rank resumes by relevance, then generate human-readable explanations of why the top candidates are good or weak matches.

This repository contains the code, configuration and scripts used to produce the results in the final project report.

---

## 1. Project Overview

### Problem

Recruiters often receive hundreds of resumes for a single role and need a way to:

1. **Retrieve** the most relevant resumes for a given job description  
2. **Explain** why a candidate is a strong, partial or poor fit

### Approach

1. **Synthetic data generation**  
   - Use a local LLM (Llama via Ollama) to generate:
     - ~100 **job descriptions** across 20+ AI and ML domains  
     - 1,000 **resumes**  
   - Each resume is labeled as:
     - `positive` (strong match)  
     - `partial` (somewhat relevant)  
     - `negative` (poor match)

2. **Representation and retrieval**
   - Encode JDs and resumes with `all-MiniLM-L6-v2` sentence transformer
   - Store dense vectors in **FAISS** indices:
     - Cosine similarity (inner product on L2-normalised embeddings)
     - L2 distance variant
   - Compare against a **TF-IDF + cosine** baseline

3. **Evaluation**
   - For each JD, rank all resumes and compute:
     - Precision@k, Recall@k, F1@k  
     - nDCG@k (strict and relaxed relevance)  
     - Mean Reciprocal Rank (MRR)
   - Use two relevance modes:
     - **Strict**: only `positive` is relevant  
     - **Relaxed**: `positive` and `partial` are relevant

4. **RAG-style explanations**
   - For a subset of JDs, retrieve top-k resumes using embeddings + FAISS
   - Prompt a local Llama model to:
     - Assign match level (high / medium / low)
     - List matched skills
     - List missing skills
     - Comment on whether the ranking looks reasonable

5. **Streamlit demo**
   - Simple UI where a user selects a JD and sees:
     - Top retrieved resumes
     - LLM explanation for each candidate

---

## 2. Repository Structure

The repository is organised roughly as:
```text

resume_job_rag/
├─ src/
│  ├─ generate_jds.py               # Generate initial synthetic job descriptions
│  ├─ generate_more_jds.py          # Extend JDs to reach ~100 total
│  ├─ generate_resumes.py           # Generate resumes with labels (positive / partial / negative)
│  ├─ dataset_stats.py              # Compute dataset statistics (counts, label distribution, lengths)
│  ├─ embed_and_index.py            # Build sentence embeddings and FAISS indices (cosine + L2)
│  ├─ evaluate_retrieval.py         # Basic retrieval metrics (Precision@5, Recall@5, F1@5)
│  ├─ advanced_eval.py              # Strict / relaxed metrics, nDCG@k, MRR
│  ├─ compare_methods.py            # Compare FAISS Cosine, FAISS L2, Vanilla Cosine, TF-IDF
│  ├─ rag_explain.py                # Generate RAG explanations using local Llama
│  ├─ app_streamlit.py              # Streamlit demo app
│  ├─ plot_scatter_embeddings.py    # Plotting scripts for PCA scatter, F1 and nDCG curves, timing plots
│  └─ ...
├─ data/
│  ├─ synthetic_raw/
│  │   ├─ jds.jsonl            # All generated job descriptions
│  │   └─ resumes.jsonl        # All generated resumes with labels
│  └─ ...
├─ outputs/
│  ├─ embeddings/              # Cached embeddings for JDs and resumes
│  ├─ indices/                 # FAISS index files
│  ├─ analysis/                # CSV metrics, sample rankings, plots
│  └─ rag/                     # Saved RAG explanations JSON
├─ README.md                   # This file
└─ (environment files / configs)
```
---

## 3. Setup

### Step 1 – Clone the repo

    git clone https://github.com/kethan14/Resume_Job_RAG_DL_Project.git
    cd Resume_Job_RAG_DL_Project

### Step 2 – Create and activate a conda environment

    conda create -n resume_rag_env python=3.11
    conda activate resume_rag_env

### Step 3 – Install Python dependencies

If `requirements.txt` exists:

    pip install -r requirements.txt

Otherwise:

    pip install sentence-transformers faiss-cpu numpy pandas scikit-learn scipy matplotlib tqdm python-dotenv requests streamlit

Install PyTorch if needed:

    pip install torch

---

## 4. Local LLM Setup (Ollama + Llama)

This project uses a **local Llama model** (for JD/resume generation and explanations) via **Ollama**.

1. Install **Ollama** from the official website.  
2. Start the Ollama server:

       ollama serve

3. Pull and run a Llama model (e.g. `llama3`):

       ollama run llama3

The code expects:

- API endpoint: `http://localhost:11434/api/generate`  
- Default model name: `llama3`  

You can change the model name inside the `call_ollama(...)` helper in the scripts.

---

## 5. Running the Pipeline

### 5.1. Generate job descriptions (JDs)

Generate an initial set of synthetic JDs:

    python src/generate_jds.py

Optionally extend to ~100 total:

    python src/generate_more_jds.py

Outputs:

- `data/synthetic_raw/jds.jsonl`  
  - Fields: `jd_id`, `title`, `domain`, `level`, `text`, `skills`

---

### 5.2. Generate labeled resumes

Generate resumes for each JD with labels (`positive`, `partial`, `negative`):

    python src/generate_resumes.py

Outputs:

- `data/synthetic_raw/resumes.jsonl`  
  - Fields: `resume_id`, `jd_id`, `label`, `domain`, `level`, `text`

---

### 5.3. Inspect dataset statistics

    python src/dataset_stats.py

This prints:

- Number of JDs and resumes  
- Domain/level distributions  
- Label distribution (positive / partial / negative)  
- Average text lengths  
- Resumes per JD  

Some versions also create plots (e.g. PCA of embeddings).

---

### 5.4. Build sentence embeddings and FAISS indices

    python src/build_faiss_indices.py

This script:

- Loads `jds.jsonl` and `resumes.jsonl`  
- Encodes each text with `all-MiniLM-L6-v2` (Sentence-Transformers)  
- L2-normalises embeddings  
- Builds:
  - A FAISS cosine (inner-product) index  
  - A FAISS L2 index  

Embeddings and indices live under `data/embeddings/` and `data/indices/`.

---

### 5.5. Basic retrieval evaluation

    python src/evaluate_retrieval.py

This reports, for each index type (L2 and Cosine/IP):

- Precision@5  
- Recall@5  
- F1@5  

---

### 5.6. Advanced metrics (strict vs relaxed)

    python src/advanced_eval.py

For `k ∈ {1, 3, 5, 10}`, this computes:

- **Strict relevance** (only `positive` counts as relevant):
  - P@k, R@k, F1@k, nDCG@k, MRR  
- **Relaxed relevance** (`positive` + `partial` relevant):
  - P@k, R@k, F1@k, nDCG@k, MRR  

These match the reported metrics in the project report.

---

### 5.7. Compare retrieval methods

    python src/compare_methods.py

Compares:

- FAISS Cosine  
- FAISS L2  
- Vanilla Cosine (NumPy)  
- TF–IDF Cosine  

Outputs:

- `outputs/analysis/jd_resume_matching_metrics.csv`  
- `outputs/analysis/method_rankings_samples.txt`  
- `outputs/analysis/avg_time_per_jd_per_method.png`  

---

### 5.8. Generate RAG explanations

    python src/rag_explain.py

This script:

- Selects a subset of JDs (e.g. 20)  
- Retrieves top-k resumes using FAISS embeddings  
- Sends JD + retrieved resumes to the local Llama model  
- Asks the LLM to:
  - Assign match level (HIGH / MEDIUM / LOW)  
  - List matched skills  
  - List missing skills  
  - Comment on whether the ranking makes sense  

Explanations are saved under:

- `outputs/rag/`

---

## 6. Streamlit Demo

To launch the interactive web app:

    conda activate resume_rag_env
    cd Resume_Job_RAG_DL_Project
    streamlit run src/app_streamlit.py

In the browser you can:

- Select a **job description**  
- View the **top retrieved resumes**  
- See **LLM-generated explanations** for each candidate  

---

## 7. Notes and Limitations

- The dataset is **synthetic** and focuses on AI/ML roles.  
- The embedding model `all-MiniLM-L6-v2` is **not** fine-tuned on real hiring data.  
- The local Llama model is used **only for generation and explanation**, not training.  
- Metrics may change slightly if you:
  - Regenerate JDs/resumes  
  - Use different models or prompts  
  - Change random seeds  

Despite these limitations, the project provides:

- A reproducible **end-to-end pipeline** for resume–JD matching  
- A comparison between **TF–IDF** and **dense embeddings + FAISS**  
- An example of **RAG-style explanations** on top of retrieval

---

## 8. Reference

This implementation corresponds to the course project:

> **Intelligent Resume–Job Matching Using LLMs and RAG**  
> Deep Learning Course Project, Fall 2025  
> Georgia State University  

For more details, see the accompanying project report.
