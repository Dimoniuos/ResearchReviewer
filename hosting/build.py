"""Build the ResearchReviewer Cloudflare Worker from the bounds-checked local corpus."""

import argparse
import json
from pathlib import Path

from alisa import claim_pipeline as pipeline
from main import LIVE_EXAMPLE, MAX_CLAIM_LENGTH, MAX_REQUEST_SIZE
from researchreviewer import corpus, memory, reviewer, safety


ROOT = Path(__file__).resolve().parents[1]
ASSETS = {
    "/": ("index.html", "text/html"),
    "/app.css": ("app.css", "text/css"),
    "/app.js": ("app.js", "text/javascript"),
}


def model_stages():
    def stage(actor, schema, prompt, max_tokens=4096):
        return {"actor": actor, "schema": schema, "prompt": prompt, "maxTokens": max_tokens}

    return {
        "search": stage("search_query", reviewer.QUERY_SCHEMA, reviewer.SEARCH_PROMPT, 1024),
        "calculate": stage("calculation_plan", reviewer.CALC_SCHEMA, reviewer.CALCULATION_PROMPT, 1024),
        "support": stage("support_analysis", pipeline.AGENT_SCHEMA, pipeline.SUPPORT_PROMPT),
        "challenge": stage("challenge_analysis", pipeline.AGENT_SCHEMA, pipeline.CHALLENGE_PROMPT),
        "single": stage("claim_answer", pipeline.ANSWER_SCHEMA, pipeline.SINGLE_PROMPT + pipeline.FINAL_RULES),
        "synthesis": stage("claim_answer", pipeline.ANSWER_SCHEMA, pipeline.SYNTHESIS_PROMPT + pipeline.FINAL_RULES),
    }


def retrieval_index():
    index = corpus.Corpus.load()
    postings = {term: [] for term in index.idf}
    for number, (counts, length) in enumerate(index.counts.values()):
        norm = 1.2 * (0.25 + 0.75 * length / index.avg_length)
        for term, count in counts.items():
            postings[term].extend((number, index.idf[term] * 2.2 * count / (count + norm)))
    return {"chunks": list(index.chunks.values()), "postings": postings}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    settings = {
        "example": LIVE_EXAMPLE,
        "maxClaim": MAX_CLAIM_LENGTH,
        "maxBody": MAX_REQUEST_SIZE,
        "maxPerPaper": corpus.MAX_PER_PAPER,
        "stopWords": sorted(corpus.STOP_WORDS),
        "overridePattern": safety.INSTRUCTION_OVERRIDE.pattern,
        "numericPattern": reviewer.NUMERIC_QUESTION.pattern,
        "stages": model_stages(),
        "verdicts": reviewer.VERDICTS,
        "calcLabels": reviewer.CALC_LABELS,
        "languages": memory.LANGUAGES,
        "details": memory.DETAILS,
    }
    assets = {
        path: [(ROOT / "web" / file).read_text(encoding="utf-8"), mime]
        for path, (file, mime) in ASSETS.items()
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as out:
        for name, value in (("settings", settings), ("index", retrieval_index()), ("assets", assets)):
            encoded = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
            out.write(f"const {name} = JSON.parse({json.dumps(encoded, ensure_ascii=False)});\n")
        out.write(Path(__file__).with_name("worker.js").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
