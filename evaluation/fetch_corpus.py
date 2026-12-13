"""Verify or rebuild the pinned PDF corpus using the SHA-256 manifest."""

import argparse
import hashlib
import json
import shutil
import ssl
import subprocess
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.error import URLError
from urllib.request import urlopen


CORPUS = Path(__file__).resolve().parent / "corpus"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download(paper, destination):
    pending = NamedTemporaryFile(dir=destination.parent, delete=False)
    staged = Path(pending.name)
    try:
        try:
            with pending, urlopen(paper["pdf_url"], timeout=45) as response:
                shutil.copyfileobj(response, pending)
        except URLError as error:
            if not isinstance(error.reason, ssl.SSLCertVerificationError):
                raise
            curl = shutil.which("curl")
            if not curl:
                raise
            subprocess.run([
                curl, "--proto", "=https", "--proto-redir", "=https", "--location",
                "--fail", "--silent", "--show-error", "--max-time", "45",
                "--output", str(staged), "--", paper["pdf_url"],
            ], check=True)
        if sha256(staged) != paper["sha256"]:
            raise ValueError("скачанный файл не совпадает с SHA-256 манифеста")
        staged.replace(destination)
    finally:
        staged.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true", help="скачать отсутствующие и повреждённые PDF")
    args = parser.parse_args()
    papers = json.loads((CORPUS / "papers.json").read_text(encoding="utf-8"))
    pdfs = CORPUS / "pdfs"
    if args.fetch:
        pdfs.mkdir(exist_ok=True)

    failures = 0
    for paper in papers:
        destination = pdfs / paper["file"]
        try:
            valid = destination.is_file() and sha256(destination) == paper["sha256"]
            if not valid:
                if not args.fetch:
                    raise ValueError("файл отсутствует или SHA-256 отличается, запустите с --fetch")
                download(paper, destination)
            print(f"OK  {paper['file']}")
        except (OSError, ValueError, subprocess.CalledProcessError) as error:
            failures += 1
            print(f"ERR {paper['file']} — {error}")

    print(f"Проверено {len(papers) - failures} из {len(papers)} PDF по SHA-256.")
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
