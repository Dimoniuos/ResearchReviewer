import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile
from unicodedata import normalize

from evaluation.fetch_corpus import CORPUS, sha256
from researchreviewer.safety import has_instruction_override


INDEX = Path(__file__).resolve().parents[1] / ".researchreviewer" / "corpus.json"
INDEX_VERSION = 2
WORDS = re.compile(r"[a-zа-яё0-9]+", re.IGNORECASE)
STOP_WORDS = set("a an and are as at be by for from in is it of on or that the to was were what with это как для что по из ли".split())
WINDOW = 260
STRIDE = 195
MAX_PER_PAPER = 3


def tokenize(text):
    return [word for word in WORDS.findall(normalize("NFKC", text).casefold()) if word not in STOP_WORDS]


def build_index(corpus=CORPUS, destination=INDEX):
    from pypdf import PdfReader

    papers = json.loads((corpus / "papers.json").read_text(encoding="utf-8"))
    chunks = []
    pages = 0
    indexed_papers = set()
    for paper in papers:
        path = corpus / "pdfs" / paper["file"]
        if not path.is_file() or sha256(path) != paper["sha256"]:
            raise ValueError(f"Нет проверенного PDF {paper['file']}. Запустите evaluation/fetch_corpus.py --fetch.")
        pdf = PdfReader(path)
        if len(pdf.pages) != paper["total_pages"]:
            raise ValueError(f"Число страниц {paper['file']} отличается от манифеста.")
        for page_number, page in enumerate(pdf.pages[:paper["substantive_pages"] + 1], 1):
            text = normalize("NFKC", page.extract_text())
            text = re.split(r"(?im)^\s*(?:\d+\.?\s+)?references\s*$", text, maxsplit=1)[0]
            text = re.sub(r"(?<=\w)-\s*\n(?=\w)", "", text)
            words = text.split()
            if not words:
                continue
            indexed_papers.add(paper["id"])
            if page_number <= paper["substantive_pages"]:
                pages += 1
            for start in range(0, len(words), STRIDE):
                chunks.append({
                    "source": f"{paper['id']}#page={page_number}&chunk={1 + start // STRIDE}",
                    "paper_id": paper["id"],
                    "title": paper["title"],
                    "page": page_number,
                    "url": f"{paper['pdf_url']}#page={page_number}",
                    "text": " ".join(words[start:start + WINDOW]),
                })
                if start + WINDOW >= len(words):
                    break
    if len(indexed_papers) < 10 or pages < 50:
        raise ValueError(f"Извлечено мало данных: {len(indexed_papers)} документов, {pages} страниц.")

    payload = {
        "documents": len(indexed_papers), "pages": pages, "chunks": chunks, "version": INDEX_VERSION,
        "manifest_sha256": sha256(corpus / "papers.json"),
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    file = NamedTemporaryFile(dir=destination.parent, mode="w", encoding="utf-8", delete=False)
    staged = Path(file.name)
    try:
        with file:
            json.dump(payload, file, ensure_ascii=False)
        staged.replace(destination)
    finally:
        staged.unlink(missing_ok=True)
    return len(indexed_papers), pages, len(chunks)


class Corpus:
    def __init__(self, chunks):
        self.chunks = {item["source"]: item for item in chunks if not has_instruction_override(item["text"])}
        self.counts = {}
        frequencies = Counter()
        for source, item in self.chunks.items():
            counts = Counter(tokenize(item["title"]) * 2 + tokenize(item["text"]))
            self.counts[source] = (counts, counts.total())
            frequencies.update(counts.keys())
        n = len(self.chunks)
        self.avg_length = sum(length for _, length in self.counts.values()) / n if n else 1
        self.idf = {term: math.log1p((n - count + 0.5) / (count + 0.5)) for term, count in frequencies.items()}

    @classmethod
    def load(cls, path=INDEX):
        if not path.is_file():
            raise ValueError("Индекс корпуса отсутствует. Запустите python -m researchreviewer.corpus.")
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("version") != INDEX_VERSION or payload["manifest_sha256"] != sha256(CORPUS / "papers.json"):
            raise ValueError("Индекс устарел. Перестройте его по текущему манифесту.")
        return cls(payload["chunks"])

    def search(self, query, limit=8):
        terms = sorted(set(tokenize(query)) & self.idf.keys())
        ranking = []
        for source, (counts, length) in self.counts.items():
            norm = 1.2 * (0.25 + 0.75 * length / self.avg_length)
            score = sum(self.idf[term] * 2.2 * counts[term] / (counts[term] + norm) for term in terms)
            if score > 0:
                ranking.append((score, source))

        selected = []
        per_paper = Counter()
        for _, source in sorted(ranking, key=lambda row: (-row[0], row[1])):
            paper = self.chunks[source]["paper_id"]
            if per_paper[paper] >= MAX_PER_PAPER:
                continue
            selected.append(source)
            per_paper[paper] += 1
            if len(selected) == limit:
                break
        return selected


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Построить постраничный индекс научных публикаций")
    parser.parse_args()
    try:
        documents, pages, fragments = build_index()
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(f"Индекс: {documents} документов, {pages} содержательных страниц, {fragments} фрагментов.")
