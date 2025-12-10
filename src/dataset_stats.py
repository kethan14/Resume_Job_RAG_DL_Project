import os
import json
from collections import Counter, defaultdict

JDS_PATH = os.path.join("data", "synthetic_raw", "jds.jsonl")
RES_PATH = os.path.join("data", "synthetic_raw", "resumes.jsonl")


def load_jsonl(path: str):
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            items.append(json.loads(line))
    return items


def avg_len(texts):
    if not texts:
        return 0
    return sum(len(t.split()) for t in texts) / len(texts)


def main():
    jds = load_jsonl(JDS_PATH)
    resumes = load_jsonl(RES_PATH)

    print("=== DATASET STATISTICS ===")
    print(f"# Job Descriptions (JDs): {len(jds)}")
    print(f"# Resumes: {len(resumes)}")

    # JD stats
    domains = [jd.get("domain", "unknown") for jd in jds]
    levels = [jd.get("level", "unknown") for jd in jds]
    jd_texts = [jd["text"] for jd in jds]

    print("\n--- JD distribution by domain (top) ---")
    for dom, cnt in Counter(domains).most_common():
        print(f"{dom}: {cnt}")

    print("\n--- JD distribution by level ---")
    for lvl, cnt in Counter(levels).items():
        print(f"{lvl}: {cnt}")

    print(f"\nAverage JD length (words): {avg_len(jd_texts):.1f}")

    # Resume stats
    labels = [r.get("label", "unknown") for r in resumes]
    res_texts = [r["text"] for r in resumes]

    print("\n--- Resume label distribution ---")
    for lab, cnt in Counter(labels).items():
        print(f"{lab}: {cnt} ({cnt / len(resumes) * 100:.1f}%)")

    print(f"\nAverage resume length (words): {avg_len(res_texts):.1f}")

    # Per-JD resume counts
    res_by_jd = defaultdict(int)
    for r in resumes:
        res_by_jd[r["jd_id"]] += 1

    counts = list(res_by_jd.values())
    print("\n--- Resumes per JD ---")
    print(f"Min resumes/JD: {min(counts)}")
    print(f"Max resumes/JD: {max(counts)}")
    print(f"Avg resumes/JD: {sum(counts) / len(counts):.2f}")

    print("\nSample (first 5 JDs):")
    for jd in jds[:5]:
        jd_id = jd["jd_id"]
        print(f"  {jd_id}: {res_by_jd.get(jd_id, 0)} resumes")


if __name__ == "__main__":
    main()
