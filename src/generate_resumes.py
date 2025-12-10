import os
import json
import requests
from collections import Counter

JDS_PATH = os.path.join("data", "synthetic_raw", "jds.jsonl")
RES_PATH = os.path.join("data", "synthetic_raw", "resumes.jsonl")


TARGET_RESUMES_PER_JD = 5  


def load_jsonl(path: str):
    items = []
    if not os.path.exists(path):
        return items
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
            "num_predict": 400,   # shorter output than before
            "temperature": 0.4,
        },
    }
    resp = requests.post(url, json=payload, timeout=180)
    resp.raise_for_status()
    data = resp.json()
    return data.get("response", "")


def build_resume_prompt(jd: dict, label: str) -> str:
    """
    label: 'positive', 'partial', 'negative'
    We generate a concise resume: summary + skills + 1–2 experiences + 1 project.
    """
    base = f"""
You are generating a synthetic resume for a candidate.

Target role: {jd['title']}
Domain: {jd['domain']}
Experience level: {jd['level']}
Job description text:
{jd['text']}

Write a concise, realistic resume including:
- 2–3 line Summary
- Skills section (5–10 skills as bullet points)
- Experience section (1–2 roles, each 2–4 bullets)
- 1 Projects section with 1–2 short projects
- Education (1–2 lines)

The resume should NOT contain any personal identifiers (no names, emails, phone).
"""

    if label == "positive":
        extra = f"""
The candidate should be a STRONG match:
- Include most of these core skills: {', '.join(jd.get('skills', []))}.
- Experience and projects should clearly align with the responsibilities in the job description.
"""
    elif label == "partial":
        extra = f"""
The candidate should be a PARTIAL match:
- Include only some of these core skills: {', '.join(jd.get('skills', []))}.
- The experience is somewhat related but missing a few important requirements.
"""
    else:  # negative
        extra = f"""
The candidate should be a POOR match:
- Use skills and experience mostly from a different domain (e.g., web, mobile apps, generic software dev).
- Avoid explicitly matching too many of these core skills: {', '.join(jd.get('skills', []))}.
"""

    return base + extra + """
Make the resume realistic but concise (roughly half a page of text).
"""


def main():
    os.makedirs(os.path.dirname(RES_PATH), exist_ok=True)

    jds = load_jsonl(JDS_PATH)
    existing_resumes = load_jsonl(RES_PATH)

    print(f"Loaded {len(jds)} JDs.")
    print(f"Loaded {len(existing_resumes)} existing resumes.")

    # Count how many resumes already exist per JD
    count_by_jd = Counter(r["jd_id"] for r in existing_resumes)
    next_resume_id = len(existing_resumes)

    # Open in append mode -> KEEP existing resumes
    out_f = open(RES_PATH, "a", encoding="utf-8")

    # We’ll cycle labels to keep variety
    label_cycle = ["positive", "partial", "negative"]

    for jd in jds:
        jd_id = jd["jd_id"]
        current = count_by_jd.get(jd_id, 0)
        if current >= TARGET_RESUMES_PER_JD:
            continue  # this JD already has enough resumes

        remaining = TARGET_RESUMES_PER_JD - current
        print(f"\nJD {jd_id}: currently {current}, generating {remaining} more...")

        for i in range(remaining):
            label = label_cycle[i % len(label_cycle)]
            prompt = build_resume_prompt(jd, label)
            print(f"  Generating {label} resume ({i+1}/{remaining}) for {jd_id}...")

            text = call_ollama(prompt)

            record = {
                "resume_id": f"R_{next_resume_id}",
                "jd_id": jd_id,
                "label": label,
                "domain": jd["domain"],
                "level": jd["level"],
                "text": text.strip(),
            }
            out_f.write(json.dumps(record) + "\n")
            next_resume_id += 1

    out_f.close()
    print("\nResume generation complete.")


if __name__ == "__main__":
    main()
