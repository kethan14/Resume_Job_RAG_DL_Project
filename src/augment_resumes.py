import os
import json
import random
from collections import defaultdict

import requests

RES_PATH = os.path.join("data", "synthetic_raw", "resumes.jsonl")

# Final target per JD, including seeds + augmented
# 10 per JD with 100 JDs => about 1000 resumes total
TARGET_TOTAL_PER_JD = 10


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
            "num_predict": 350,
            "temperature": 0.5,
        },
    }
    resp = requests.post(url, json=payload, timeout=180)
    resp.raise_for_status()
    data = resp.json()
    return data.get("response", "")


def build_rewrite_prompt(resume_text: str, label: str, domain: str, level: str) -> str:
    return f"""
You are rewriting a synthetic resume.

The original resume text is below. You must create a NEW resume variant for the same type of candidate and job context.

Constraints:
- Keep the same overall match level to the target job: {label.upper()} match.
  * HIGH match (positive): clearly aligned with {domain}, at {level} level.
  * MEDIUM match (partial): somewhat related to {domain}, but missing some requirements.
  * LOW match (negative): mostly a different domain; only weakly related to {domain}.
- Do NOT include any personal identifiers (no name, email, phone).
- You MUST change wording and structure:
  * Rephrase bullets.
  * Change tools / libraries slightly (but consistent with the label).
  * Reorder or regroup experience and projects.
- Keep it concise: similar length or slightly shorter than the original.

Original resume:
\"\"\"{resume_text}\"\"\"

Now write a NEW resume variant that satisfies these constraints.
"""


def main():
    resumes = load_jsonl(RES_PATH)
    print(f"Loaded {len(resumes)} existing resumes.")

    # Group resumes by JD
    by_jd = defaultdict(list)
    for r in resumes:
        by_jd[r["jd_id"]].append(r)

    print("Current resume counts per JD (sample):")
    for jd_id, lst in list(by_jd.items())[:5]:
        print(f"  {jd_id}: {len(lst)}")

    next_resume_id = len(resumes)
    out_f = open(RES_PATH, "a", encoding="utf-8")

    jd_ids = list(by_jd.keys())
    random.shuffle(jd_ids)

    for jd_id in jd_ids:
        current = len(by_jd[jd_id])
        if current >= TARGET_TOTAL_PER_JD:
            continue

        needed = TARGET_TOTAL_PER_JD - current
        print(f"\nJD {jd_id}: currently {current}, need {needed} more (via rewrites).")

        seed_resumes = by_jd[jd_id]
        if not seed_resumes:
            continue

        idx = 0
        for i in range(needed):
            seed = seed_resumes[idx % len(seed_resumes)]
            idx += 1

            label = seed["label"]
            domain = seed.get("domain", "")
            level = seed.get("level", "")
            original_text = seed["text"]

            prompt = build_rewrite_prompt(original_text, label, domain, level)
            print(f"  Rewriting {label} resume ({i+1}/{needed}) for {jd_id}...")

            new_text = call_ollama(prompt)

            new_record = {
                "resume_id": f"R_{next_resume_id}",
                "jd_id": jd_id,
                "label": label,
                "domain": domain,
                "level": level,
                "text": new_text.strip(),
            }
            out_f.write(json.dumps(new_record) + "\n")
            next_resume_id += 1

    out_f.close()
    print("\nAugmentation complete. New total resumes will be the number of lines in resumes.jsonl.")


if __name__ == "__main__":
    main()
