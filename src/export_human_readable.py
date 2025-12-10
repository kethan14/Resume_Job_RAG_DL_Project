import os
import json

RAW_DIR = os.path.join("data", "synthetic_raw")
OUT_DIR = os.path.join("data", "human_readable")

JDS_PATH = os.path.join(RAW_DIR, "jds.jsonl")
RES_PATH = os.path.join(RAW_DIR, "resumes.jsonl")

os.makedirs(OUT_DIR, exist_ok=True)


def load_jsonl(path):
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            items.append(json.loads(line))
    return items


def export_jds():
    jds = load_jsonl(JDS_PATH)
    out_path = os.path.join(OUT_DIR, "jds_readable.txt")

    with open(out_path, "w", encoding="utf-8") as f:
        for i, jd in enumerate(jds, start=1):
            f.write(f"=== Job {i} ===\n")
            f.write(f"JD ID    : {jd.get('jd_id', '')}\n")
            f.write(f"Title    : {jd.get('title', '')}\n")
            f.write(f"Domain   : {jd.get('domain', '')}\n")
            f.write(f"Level    : {jd.get('level', '')}\n\n")
            f.write("Job Description:\n")
            f.write(jd.get("text", "").strip())
            f.write("\n\n" + "=" * 80 + "\n\n")

    print(f"Saved human-readable JDs to {out_path}")


def export_resumes():
    resumes = load_jsonl(RES_PATH)
    out_path = os.path.join(OUT_DIR, "resumes_readable.txt")

    with open(out_path, "w", encoding="utf-8") as f:
        for i, r in enumerate(resumes, start=1):
            f.write(f"=== Resume {i} ===\n")
            f.write(f"Resume ID : {r.get('resume_id', '')}\n")
            f.write(f"Label     : {r.get('label', '')}\n")
            f.write(f"Domain    : {r.get('domain', '')}\n")
            f.write(f"Level     : {r.get('level', '')}\n")
            f.write(f"JD ID (generated for) : {r.get('jd_id', '')}\n\n")
            f.write("Resume Text:\n")
            f.write(r.get("text", "").strip())
            f.write("\n\n" + "=" * 80 + "\n\n")

    print(f"Saved human-readable resumes to {out_path}")


def main():
    export_jds()
    export_resumes()


if __name__ == "__main__":
    main()
