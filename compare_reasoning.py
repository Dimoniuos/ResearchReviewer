import argparse
import json
import time
from datetime import date
from pathlib import Path

from alisa.config import build_client
from alisa.parser import as_client, parse_query


class ReasoningClient:
    def __init__(self, inner, mode):
        self.inner, self.mode = inner, mode

    def create(self, **kwargs):
        if self.mode == "none":
            kwargs["reasoning_effort"] = "none"
        return self.inner.create(**kwargs)


def compare(client):
    cases = json.loads(Path(__file__).with_name("cases.json").read_text())
    rows = []
    for mode in ("default", "none"):
        wrapped = as_client(ReasoningClient(client.chat.completions, mode))
        for case in cases:
            start = time.monotonic()
            try:
                actual = parse_query(case["query"], wrapped, today=date(2026, 7, 21))
                checks = {
                    k: (
                        bool(actual.get("clarification"))
                        if k == "clarification_required"
                        else actual.get(k) == v
                    )
                    for k, v in case["expected"].items()
                }
                row = {
                    **case,
                    "mode": mode,
                    "actual": actual,
                    "checks": checks,
                    "passed": all(checks.values()),
                    "status": "completed",
                }
            except Exception as exc:
                row = {
                    **case,
                    "mode": mode,
                    "passed": False,
                    "status": "error",
                    "error": str(exc),
                }
            row["seconds"] = round(time.monotonic() - start, 3)
            rows.append(row)
            print(case["id"], mode, row["passed"], flush=True)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "x", encoding="utf-8") as f:
        json.dump(compare(build_client()), f, ensure_ascii=False, indent=2)
