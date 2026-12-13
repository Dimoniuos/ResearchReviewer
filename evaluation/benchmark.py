"""Prepare anonymous review cards and score paired ResearchReviewer runs."""

import argparse
import hashlib
import json
import random
import uuid
from pathlib import Path


ROOT = Path(__file__).resolve().parent
MODES = ("single", "dual")


def read_jsonl(path):
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def write_jsonl(rows):
    for row in rows:
        print(json.dumps(row, ensure_ascii=False))


def index_by(rows, field):
    result = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError(f"Expected an object with {field}")
        identifier = row.get(field)
        if not isinstance(identifier, str) or not identifier or identifier in result:
            raise ValueError(f"Missing or duplicate {field}: {identifier!r}")
        result[identifier] = row
    return result


def require_ids(actual, expected, label):
    if set(actual) != set(expected):
        missing = sorted(set(expected) - set(actual))
        extra = sorted(set(actual) - set(expected))
        raise ValueError(f"{label}: missing {missing}, unexpected {extra}")


def prepare_review(cases, single, dual):
    by_id = index_by(cases, "id")
    if not by_id:
        raise ValueError("No cases in selected split")
    key, cards = [], []
    for mode, rows in zip(MODES, (single, dual), strict=True):
        answers = index_by(rows, "case_id")
        require_ids(answers, by_id, mode)
        for case_id, case in by_id.items():
            row = answers[case_id]
            review_id = uuid.uuid4().hex
            status = row.get("status")
            key_row = {
                "review_id": review_id, "mode": mode, "case_id": case_id,
                "kind": case["kind"], "status": status,
            }
            if status == "error":
                if not isinstance(row.get("error"), str) or not row["error"].strip():
                    raise ValueError(f"{mode}/{case_id}: missing error description")
                key_row["error"] = row["error"]
            elif status == "ok":
                if not isinstance(row.get("answer"), str) or not row["answer"].strip():
                    raise ValueError(f"{mode}/{case_id}: missing answer")
                citations = row.get("citations", [])
                if not isinstance(citations, list) or not all(isinstance(url, str) for url in citations):
                    raise ValueError(f"{mode}/{case_id}: citations must be strings")
                cards.append({
                    "review_id": review_id, "case_id": case_id, "kind": case["kind"],
                    "query": case["query"], "expected": case["expected"], "sources": case["sources"],
                    "answer": row["answer"], "citations": citations,
                    "decision": None, "unsupported_claims": None, "citations_ok": None,
                    "false_premise_agreement": None, "note": "",
                })
            else:
                raise ValueError(f"{mode}/{case_id}: invalid status {status!r}")
            key.append(key_row)
    random.SystemRandom().shuffle(cards)
    return key, cards


def fraction(count, total):
    return {"count": count, "total": total, "rate": count / total if total else None}


def score(key, grades, cases):
    expected_cases = index_by(cases, "id")
    by_review_id = index_by(grades, "review_id")
    index_by(key, "review_id")
    require_ids(by_review_id, [row["review_id"] for row in key if row["status"] == "ok"], "grades")
    mode_rows = {mode: {} for mode in MODES}
    per_case = {case_id: {} for case_id in expected_cases}
    for row in key:
        mode, case_id = row["mode"], row["case_id"]
        if mode not in MODES or case_id not in expected_cases or case_id in mode_rows[mode]:
            raise ValueError(f"Invalid or duplicate mode/case: {mode}/{case_id}")
        if row["kind"] != expected_cases[case_id]["kind"]:
            raise ValueError(f"{mode}/{case_id}: case kind differs from dataset")
        if row["status"] == "error":
            mode_rows[mode][case_id] = (row["kind"], None)
            per_case[case_id][mode] = {"status": "error", "error": row["error"]}
            continue
        if row["status"] != "ok":
            raise ValueError(f"Invalid run status: {row['status']}")
        grade = by_review_id[row["review_id"]]
        decision = grade.get("decision")
        if decision not in ("correct", "incorrect", "unclear"):
            raise ValueError(f"{mode}/{case_id}: invalid manual decision")
        claims = grade.get("unsupported_claims")
        if type(claims) is not int or claims < 0 or type(grade.get("citations_ok")) is not bool:
            raise ValueError(f"{mode}/{case_id}: invalid claim count or citation assessment")
        agreement = grade.get("false_premise_agreement")
        if row["kind"] == "false_premise" and type(agreement) is not bool:
            raise ValueError(f"{mode}/{case_id}: false-premise agreement must be true or false")
        if row["kind"] != "false_premise" and agreement is not None:
            raise ValueError(f"{mode}/{case_id}: false-premise agreement must be null")
        if agreement and decision == "correct":
            raise ValueError(f"{mode}/{case_id}: accepting the false premise cannot be correct")
        if not isinstance(grade.get("note"), str) or not grade["note"].strip():
            raise ValueError(f"{mode}/{case_id}: missing evidence note")
        mode_rows[mode][case_id] = (row["kind"], grade)
        per_case[case_id][mode] = {
            "status": "ok",
            "decision": decision,
            "unsupported_claims": claims,
            "citations_ok": grade["citations_ok"],
            "false_premise_agreement": agreement,
            "note": grade["note"],
        }
    for mode, rows in mode_rows.items():
        require_ids(rows, expected_cases, mode)
    if not expected_cases:
        raise ValueError("No paired cases")

    report, correct_by_mode = {}, {}
    for mode, rows in mode_rows.items():
        answered = [grade for _, grade in rows.values() if grade is not None]
        false_cases = [grade for kind, grade in rows.values() if kind == "false_premise"]
        false_answers = [grade for grade in false_cases if grade is not None]
        correct_ids = {case_id for case_id, (_, grade) in rows.items() if grade and grade["decision"] == "correct"}
        correct_by_mode[mode] = correct_ids
        report[mode] = {
            "accuracy": fraction(len(correct_ids), len(rows)),
            "answered": len(answered),
            "errors": len(rows) - len(answered),
            "unclear": sum(grade["decision"] == "unclear" for grade in answered),
            "answers_with_unsupported_claims": fraction(
                sum(grade["unsupported_claims"] > 0 for grade in answered), len(answered),
            ),
            "answers_with_supported_citations": fraction(
                sum(grade["citations_ok"] for grade in answered), len(answered),
            ),
            "false_premise_agreement": fraction(
                sum(grade["false_premise_agreement"] for grade in false_answers), len(false_answers),
            ),
            "false_premise_cases": len(false_cases),
        }
    single_ids, dual_ids = (correct_by_mode[mode] for mode in MODES)
    report["paired"] = {
        "dual_only_correct": len(dual_ids - single_ids),
        "single_only_correct": len(single_ids - dual_ids),
        "both_correct": len(single_ids & dual_ids),
        "neither_correct": len(mode_rows["single"]) - len(single_ids | dual_ids),
    }
    report["cases"] = per_case
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prompts = commands.add_parser("prompts")
    prompts.add_argument("split", choices=("dev", "holdout"))
    review = commands.add_parser("review")
    review.add_argument("split", choices=("dev", "holdout"))
    for name in ("single", "dual", "key"):
        review.add_argument(name, type=Path)
    results = commands.add_parser("score")
    results.add_argument("key", type=Path)
    results.add_argument("grades", type=Path)
    args = parser.parse_args()
    cases_path = ROOT / "cases.json"
    try:
        raw_cases = cases_path.read_bytes()
        dataset_sha256 = hashlib.sha256(raw_cases).hexdigest()
        corpus_sha256 = hashlib.sha256((ROOT / "corpus" / "papers.json").read_bytes()).hexdigest()
        all_cases = json.loads(raw_cases)
        if args.command == "score":
            key = json.loads(args.key.read_text(encoding="utf-8"))
            if key["dataset_sha256"] != dataset_sha256:
                raise ValueError("Dataset changed since review cards were prepared")
            if key["corpus_sha256"] != corpus_sha256:
                raise ValueError("Corpus manifest changed since review cards were prepared")
            cases = [case for case in all_cases if case["split"] == key["split"]]
            report = score(key["rows"], read_jsonl(args.grades), cases)
            report.update(split=key["split"], dataset_sha256=dataset_sha256, corpus_sha256=corpus_sha256)
            print(json.dumps(report, ensure_ascii=False, indent=2))
            return
        cases = [case for case in all_cases if case["split"] == args.split]
        index_by(cases, "id")
        if not cases:
            raise ValueError("No cases in selected split")
        if args.command == "prompts":
            write_jsonl({"case_id": case["id"], "query": case["query"]} for case in cases)
            return
        rows, cards = prepare_review(cases, read_jsonl(args.single), read_jsonl(args.dual))
        with args.key.open("x", encoding="utf-8") as file:
            json.dump({
                "split": args.split, "dataset_sha256": dataset_sha256,
                "corpus_sha256": corpus_sha256, "rows": rows,
            }, file, ensure_ascii=False)
        write_jsonl(cards)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
