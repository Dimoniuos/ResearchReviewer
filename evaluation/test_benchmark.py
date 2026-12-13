import hashlib
import ssl
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from urllib.error import URLError

from benchmark import prepare_review, score
from fetch_corpus import download


CASES = [
    {"id": "T01", "kind": "false_premise", "query": "Вопрос", "expected": ["Факт"], "sources": []},
    {"id": "T02", "kind": "direct", "query": "Вопрос", "expected": ["Факт"], "sources": []},
]


class BenchTest(unittest.TestCase):
    def setUp(self):
        answer = {"status": "ok", "answer": "Ответ", "citations": []}
        self.single = [{"case_id": "T01", **answer}, {"case_id": "T02", "status": "error", "error": "timeout"}]
        self.dual = [{"case_id": case["id"], **answer} for case in CASES]

    def test_requires_exact_cases_once_per_mode(self):
        for bad in (self.single[:1], self.single + self.single[:1]):
            with self.assertRaises(ValueError):
                prepare_review(CASES, bad, self.dual)
        with self.assertRaises(ValueError):
            prepare_review([], [], [])
        with self.assertRaises(ValueError):
            prepare_review(CASES, [[]], self.dual)

    def test_cards_hide_mode_and_errors_need_no_grade(self):
        key, cards = prepare_review(CASES, self.single, self.dual)
        self.assertEqual(len(cards), 3)
        self.assertEqual(len(key), 4)
        self.assertTrue(all("mode" not in card and "status" not in card for card in cards))
        self.assertTrue(all("expected" in card and "sources" in card for card in cards))

    def test_accuracy_counts_errors_and_unclear_but_claim_rates_use_answers(self):
        key, _ = prepare_review(CASES, self.single, self.dual)
        grades = []
        for row in key:
            if row["status"] == "error":
                continue
            is_single = row["mode"] == "single"
            is_false = row["case_id"] == "T01"
            grades.append({
                "review_id": row["review_id"],
                "decision": "incorrect" if is_single else "correct" if is_false else "unclear",
                "unsupported_claims": int(is_single),
                "citations_ok": not is_single,
                "false_premise_agreement": is_single if is_false else None,
                "note": "Сопоставлено с рубрикой.",
            })
        out = score(key, grades, CASES)
        self.assertEqual(out["single"]["accuracy"], {"count": 0, "total": 2, "rate": 0.0})
        self.assertEqual(out["single"]["answers_with_unsupported_claims"]["total"], 1)
        self.assertEqual(out["single"]["false_premise_agreement"]["count"], 1)
        self.assertEqual(out["dual"]["unclear"], 1)
        self.assertEqual(out["dual"]["accuracy"]["rate"], 0.5)
        self.assertEqual(out["paired"], {"dual_only_correct": 1, "single_only_correct": 0, "both_correct": 0, "neither_correct": 1})
        self.assertEqual(out["cases"]["T02"]["single"], {"status": "error", "error": "timeout"})
        self.assertEqual(out["cases"]["T01"]["dual"]["decision"], "correct")
        with self.assertRaises(ValueError):
            score(key, grades[1:], CASES)
        with self.assertRaises(ValueError):
            score(key, grades, CASES[:1])
        altered_key = [dict(row) for row in key]
        altered_key[0]["kind"] = "direct"
        altered_grades = [
            {**grade, "false_premise_agreement": None}
            if grade["review_id"] == altered_key[0]["review_id"] else grade
            for grade in grades
        ]
        with self.assertRaises(ValueError):
            score(altered_key, altered_grades, CASES)
        grades[0]["decision"] = "correct"
        with self.assertRaises(ValueError):
            score(key, grades, CASES)
        grades[0]["decision"] = "incorrect"
        grades[0]["unsupported_claims"] = True
        with self.assertRaises(ValueError):
            score(key, grades, CASES)


class CorpusDownloadTest(unittest.TestCase):
    def test_cert_failure_falls_back_to_curl_with_tls_and_digest_checks(self):
        body = b"fixture PDF bytes"
        paper = {
            "pdf_url": "https://arxiv.org/pdf/example",
            "sha256": hashlib.sha256(body).hexdigest(),
        }

        def fake_curl(command, check):
            self.assertTrue(check)
            self.assertIn("=https", command)
            self.assertNotIn("--insecure", command)
            Path(command[command.index("--output") + 1]).write_bytes(body)

        with TemporaryDirectory() as directory:
            target = Path(directory) / "sample.pdf"
            with patch("fetch_corpus.urlopen", side_effect=URLError(ssl.SSLCertVerificationError())), \
                    patch("shutil.which", return_value="/usr/bin/curl"), \
                    patch("subprocess.run", side_effect=fake_curl):
                download(paper, target)
            self.assertEqual(target.read_bytes(), body)
