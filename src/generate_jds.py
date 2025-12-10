import os
import json
import requests

# Where to save the generated JDs
OUTPUT_PATH = os.path.join("data", "synthetic_raw", "jds.jsonl")

# You can tweak this later with more roles/domains
JD_TEMPLATES = [
    {
        "jd_id": "JD_ML_1",
        "title": "Junior Machine Learning Engineer",
        "domain": "Machine Learning",
        "level": "junior",
        "skills": ["Python", "Scikit-learn", "Pandas", "Regression", "Classification"]
    },
    {
        "jd_id": "JD_DS_1",
        "title": "Junior Data Scientist",
        "domain": "Data Science",
        "level": "junior",
        "skills": ["Python", "SQL", "Statistics", "A/B Testing", "Data Visualization"]
    },
    {
        "jd_id": "JD_NLP_1",
        "title": "NLP Engineer (Entry Level)",
        "domain": "NLP",
        "level": "junior",
        "skills": ["Python", "Transformers", "LLMs", "Text Classification", "Embeddings"]
    },
    {
        "jd_id": "JD_GENAI_1",
        "title": "Generative AI Engineer",
        "domain": "Generative AI",
        "level": "junior",
        "skills": ["LLMs", "Prompt Engineering", "LangChain", "Vector Databases", "Python"]
    },
    {
        "jd_id": "JD_CV_1",
        "title": "Computer Vision Engineer (Junior)",
        "domain": "Computer Vision",
        "level": "junior",
        "skills": ["Python", "PyTorch", "CNNs", "Image Classification", "OpenCV"]
    }
]


def call_ollama(prompt: str, model: str = "llama3") -> str:
    """
    Call Ollama's HTTP API with a simple prompt.
    Make sure Ollama is running and 'llama3' model is pulled.
    """
    url = "http://localhost:11434/api/generate"
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False
    }
    resp = requests.post(url, json=payload, timeout=120)
    resp.raise_for_status()
    data = resp.json()
    return data.get("response", "")


def build_jd_prompt(template: dict) -> str:
    """
    Build a prompt for the LLM to generate a realistic JD.
    """
    return f"""
You are an expert technical recruiter.

Write a realistic job description for the following role.

Title: {template['title']}
Domain: {template['domain']}
Experience level: {template['level']}
Core skills: {', '.join(template['skills'])}

The job description should include:
- A short company-style intro.
- Responsibilities (bullet points).
- Required skills (bullet points).
- Nice-to-have skills.
- Qualifications and experience.

Write it as a normal English job description with clear structure.
Do NOT invent company names or personal names.
"""


def main():
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        for tmpl in JD_TEMPLATES:
            prompt = build_jd_prompt(tmpl)
            print(f"Generating JD for: {tmpl['title']} ({tmpl['jd_id']})...")
            jd_text = call_ollama(prompt)

            record = {
                "jd_id": tmpl["jd_id"],
                "title": tmpl["title"],
                "domain": tmpl["domain"],
                "level": tmpl["level"],
                "skills": tmpl["skills"],
                "text": jd_text.strip()
            }
            f.write(json.dumps(record) + "\n")

    print(f"\nSaved JDs to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
