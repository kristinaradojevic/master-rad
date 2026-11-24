"""Count how many defendants each real verdict has, with an LLM.

Regex detection of multiple defendants proved unreliable here (different
grammatical constructions, Serbian-specific Cyrillic letters, names of
attorneys/victims in the same window). The structured-field schema models
exactly one defendant, so multi-defendant verdicts produce training pairs
whose target covers people the input never mentions.

Writes ml/data/defendant_counts.json: {filename: count}.

Usage:
    python ml/preprocess/count_defendants.py
"""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
load_dotenv(REPO_ROOT / "backend" / ".env")

EXTRACTED_DIR = REPO_ROOT / "ml" / "data" / "extracted"
OUT_FILE = REPO_ROOT / "ml" / "data" / "defendant_counts.json"
MODEL = "gpt-4o-mini"
INTRO_CHARS = 6000

SCHEMA = {
    "type": "object",
    "properties": {"defendant_count": {"type": "integer"}},
    "required": ["defendant_count"],
    "additionalProperties": False,
}

client = OpenAI()


def count(name: str) -> tuple[str, int | None]:
    text = (EXTRACTED_DIR / name).read_text(encoding="utf-8")[:INTRO_CHARS]
    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Na osnovu uvodnog dela srpske krivične presude odredi koliko "
                        "različitih okrivljenih se u njoj sudi (svaka osoba koja je "
                        "okrivljena se računa; branioci, oštećeni, svedoci i tužioci "
                        "se ne računaju)."
                    ),
                },
                {"role": "user", "content": text},
            ],
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "defendants", "schema": SCHEMA, "strict": True},
            },
        )
        return name, json.loads(response.choices[0].message.content)["defendant_count"]
    except Exception as e:
        print(f"FAILED: {name} ({e})")
        return name, None


def main():
    names = sorted(p.name for p in EXTRACTED_DIR.glob("*.txt"))
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = dict(pool.map(count, names))
    OUT_FILE.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    multi = {n: c for n, c in results.items() if c is not None and c > 1}
    print(f"{len(multi)}/{len(results)} verdicts have more than one defendant")
    for n, c in sorted(multi.items()):
        print(f"  {c}  {n}")


if __name__ == "__main__":
    main()
