import os
import json
import requests
from itertools import product

# Where we store all JDs
JDS_PATH = os.path.join("data", "synthetic_raw", "jds.jsonl")

# Domain / level definitions
DOMAINS = [
    "Machine Learning Engineer",
    "Data Scientist",
    "NLP Engineer",
    "Computer Vision Engineer",
    "Generative AI Engineer",
    "MLOps Engineer",
    "Recommendation Systems Engineer",
    "Time Series / Forecasting",
    "Reinforcement Learning Engineer",
    "Applied Scientist (Search/Ranking)",
    "Data Engineer (ML-focused)",
    "Healthcare / Bioinformatics ML Engineer",
    "Finance / Quant ML Engineer",
    "Speech / Audio ML Engineer",
    "Graph ML Engineer",
    "Anomaly Detection / Security ML Engineer",
    "ML Research Intern",
    "LLM Engineer",
    "Experimentation / A/B Testing Scientist",
    "Analytics Engineer (ML-heavy)",
]

LEVELS = ["Junior", "Mid-level", "Senior"]

CORE_SKILLS_BY_DOMAIN = {
    "Machine Learning Engineer": ["Python", "Scikit-learn", "PyTorch", "Regression", "Classification"],
    "Data Scientist": ["Python", "SQL", "Statistics", "A/B Testing", "Data Visualization"],
    "NLP Engineer": ["Python", "Transformers", "LLMs", "Text Classification", "Embeddings"],
    "Computer Vision Engineer": ["Python", "PyTorch", "CNNs", "Image Classification", "OpenCV"],
    "Generative AI Engineer": ["LLMs", "Prompt Engineering", "LangChain", "Vector Databases"],
    "MLOps Engineer": ["ML Pipelines", "CI/CD", "Docker", "Kubernetes", "Monitoring"],
    "Recommendation Systems Engineer": ["Collaborative Filtering", "Ranking", "Implicit Feedback", "Python"],
    "Time Series / Forecasting": ["Time series", "ARIMA", "LSTM", "Forecasting", "Python"],
    "Reinforcement Learning Engineer": ["RL", "Gym", "Policy Gradients", "Python"],
    "Applied Scientist (Search/Ranking)": ["IR", "Ranking", "Click Models", "Python"],
    "Data Engineer (ML-focused)": ["Python", "Spark", "Airflow", "ETL", "SQL"],
    "Healthcare / Bioinformatics ML Engineer": ["Bioinformatics", "Python", "Survival Analysis", "Healthcare Data"],
    "Finance / Quant ML Engineer": ["Time series", "Risk Modeling", "Python", "Pandas"],
    "Speech / Audio ML Engineer": ["Audio Processing", "Spectrograms", "RNNs", "Python"],
    "Graph ML Engineer": ["Graph Neural Networks", "PyTorch Geometric", "NetworkX"],
    "Anomaly Detection / Security ML Engineer": ["Anomaly Detection", "Isolation Forest", "Python"],
    "ML Research Intern": ["ML Theory", "Python", "PyTorch", "Experiments"],
    "LLM Engineer": ["LLMs", "Prompt Engineering", "RAG", "Vector Databases"],
    "Experimentation / A/B Testing Scientist": ["A/B Testing", "Statistics", "SQL", "Python"],
    "Analytics Engineer (ML-heavy)": ["DBT", "SQL", "BI Tools", "Python"],
}


def call_ollama(prompt: str, model: str = "llama3") -> str:
    """
    Call local Ollama to generate JD text.
    """
    url = "http://localhost:11434/api/generate"
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
    }
    resp = requests.post(url, json=payload, timeout=120)
    resp.raise_for_status()
    data = resp.json()
    return data.get("response", "")


def build_jd_prompt(title: str, domain: str, level: str, skills: list) -> str:
    return f"""
You are an expert technical recruiter.

Write a realistic job description for the following role.

Title: {title}
Domain: {domain}
Experience level: {level}
Core skills: {', '.join(skills)}

The job description should include:
- A short company-style intro.
- Responsibilities (bullet points).
- Required skills (bullet points).
- Nice-to-have skills.
- Qualifications and experience.

Write it as a normal English job description with clear structure.
Do NOT invent company names or personal names.
"""


def load_existing_jds(path: str):
    items = []
    if not os.path.exists(path):
        return items
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            items.append(json.loads(line))
    return items


def main():
    os.makedirs(os.path.dirname(JDS_PATH), exist_ok=True)

    existing_jds = load_existing_jds(JDS_PATH)
    print(f"Found {len(existing_jds)} existing JDs (these will be kept).")

    # Figure out how many JD_EXTRA_* already exist, so we don't reuse IDs
    existing_ids = {j["jd_id"] for j in existing_jds}
    extra_existing = [jid for jid in existing_ids if jid.startswith("JD_EXTRA_")]
    start_idx = len(extra_existing)

    # How many NEW JDs you want to add in THIS run
    max_new_jds = 55  # you can change this number if needed

    new_counter = 0

    # Append mode: keep old JDs, just add new ones
    with open(JDS_PATH, "a", encoding="utf-8") as f:
        for domain, level in product(DOMAINS, LEVELS):
            if new_counter >= max_new_jds:
                break

            title = f"{level} {domain}"
            skills = CORE_SKILLS_BY_DOMAIN.get(domain, ["Python", "Machine Learning"])

            # New IDs start after existing JD_EXTRA_* count
            jd_id = f"JD_EXTRA_{start_idx + new_counter:03d}"
            print(f"Generating NEW JD {new_counter + 1}/{max_new_jds}: {jd_id} - {title}")

            prompt = build_jd_prompt(title, domain, level, skills)
            jd_text = call_ollama(prompt)

            record = {
                "jd_id": jd_id,
                "title": title,
                "domain": domain,
                "level": level,
                "skills": skills,
                "text": jd_text.strip(),
            }
            f.write(json.dumps(record) + "\n")
            new_counter += 1

    total = len(existing_jds) + new_counter
    print(f"\nAdded {new_counter} new JDs. Total JDs now: {total}")


if __name__ == "__main__":
    main()
