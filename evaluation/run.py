"""Run both project modes on the same retrieved evidence and write reviewable JSONL."""

import argparse
import json
import logging
from contextlib import ExitStack
from pathlib import Path

from openai import OpenAIError

from alisa.config import MODEL, build_client
from evaluation.benchmark import MODES, ROOT, index_by
from evaluation.fetch_corpus import sha256
from researchreviewer.corpus import INDEX, Corpus
from researchreviewer.reviewer import Reviewer, ToolError


PIPELINE_MODES = dict(zip(MODES, ("single_agent", "two_agents"), strict=True))
RUN_ERRORS = (OpenAIError, TimeoutError, ValueError, ToolError)


def paired_results(reviewer, case_id, query):
    try:
        prepared = reviewer.prepare(query)
    except RUN_ERRORS as error:
        return {mode: {"case_id": case_id, "status": "error", "error": f"prepare:{type(error).__name__}"}
                for mode in MODES}

    results = {}
    for mode in MODES:
        try:
            answer = reviewer.answer(query, prepared, PIPELINE_MODES[mode])
            results[mode] = {
                "case_id": case_id, "status": "ok", "answer": answer["answer"], "verdict": answer["verdict"],
                "citations": list(dict.fromkeys(source["url"] for source in answer["sources"])),
                "retrieved_sources": [item["source"] for item in prepared["evidence"]], "metrics": answer["metrics"],
            }
        except RUN_ERRORS as error:
            results[mode] = {"case_id": case_id, "status": "error", "error": f"answer:{type(error).__name__}"}
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("dev", "holdout"))
    parser.add_argument("out", type=Path, help="Новый каталог результатов")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    cases_path = ROOT / "cases.json"
    try:
        reviewer = Reviewer(Corpus.load(), build_client())
        cases = index_by([case for case in json.loads(cases_path.read_text(encoding="utf-8"))
                          if case["split"] == args.split], "id")
        args.out.mkdir(parents=True, exist_ok=False)
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"{error}\n")

    failures = 0
    with ExitStack() as stack:
        files = {mode: stack.enter_context((args.out / f"{mode}.jsonl").open("x", encoding="utf-8")) for mode in MODES}
        for case_id, case in cases.items():
            results = paired_results(reviewer, case_id, case["query"])
            for mode, row in results.items():
                print(json.dumps(row, ensure_ascii=False), file=files[mode], flush=True)
                failures += row["status"] == "error"
            print(f"{case_id}: " + ", ".join(f"{mode}={row['status']}" for mode, row in results.items()))

    (args.out / "run.json").write_text(json.dumps({
        "split": args.split, "cases": len(cases), "errors": failures, "model": MODEL.split("/")[-2],
        "dataset_sha256": sha256(cases_path), "index_sha256": sha256(INDEX),
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
