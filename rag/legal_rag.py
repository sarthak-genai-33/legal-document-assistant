"""Document loading, chunking and retrieval.

Retrieval is BM25 by default, so the project runs without an API key. Pass an
embeddings object to use vector search instead.
"""

import re
from dataclasses import dataclass
from pathlib import Path

import docx2txt
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from rank_bm25 import BM25Plus

SUPPORTED_TYPES = {".pdf", ".docx", ".txt"}

STOPWORDS = {
    "a", "an", "and", "any", "are", "as", "at", "be", "by", "can", "do", "does", "for",
    "from", "get", "has", "have", "how", "i", "in", "include", "is", "it", "its", "many",
    "may", "much", "must", "my", "of", "on", "or", "over", "required", "than", "that", "the",
    "their", "this", "to", "was", "what", "when", "where", "which", "who", "will", "with",
    "agreement", "contract", "employee", "company",
}


@dataclass(frozen=True)
class Chunk:
    id: int
    source: str
    text: str


def tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    # Light plural stripping, so "laptops" matches "laptop".
    return [w[:-1] if len(w) > 3 and w.endswith("s") else w for w in words if w not in STOPWORDS]


def load_text(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return "\n\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
    if suffix == ".docx":
        return docx2txt.process(str(path))
    if suffix == ".txt":
        return path.read_text(encoding="utf-8")
    raise ValueError(f"Unsupported file type: {suffix or 'none'}")


class LegalRAG:
    def __init__(
        self,
        embeddings: Embeddings | None = None,
        chunk_size: int = 400,
        min_overlap: int = 2,
        min_similarity: float = 0.3,
    ):
        self.min_overlap = min_overlap
        self.min_similarity = min_similarity
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size, chunk_overlap=0, separators=["\n\n", "\n", ". ", " "]
        )
        self._chunks: list[Chunk] = []
        self._tokens: list[list[str]] = []
        self._bm25: BM25Plus | None = None
        self._vectors = InMemoryVectorStore(embeddings) if embeddings else None

    def add_file(self, path: str | Path, source: str | None = None) -> int:
        path = Path(path)
        return self.add_text(load_text(path), source or path.name)

    def add_text(self, text: str, source: str) -> int:
        pieces = [p.strip() for p in self._splitter.split_text(text) if p.strip()]
        if not pieces:
            raise ValueError("No readable text found in the document")
        start = len(self._chunks) + 1
        new = [Chunk(start + i, source, piece) for i, piece in enumerate(pieces)]
        if self._vectors:
            self._vectors.add_texts([c.text for c in new], [{"id": c.id} for c in new])
        self._chunks.extend(new)
        self._tokens.extend(tokenize(c.text) for c in new)
        self._bm25 = BM25Plus(self._tokens)
        return len(new)

    def search(self, question: str, k: int = 3) -> list[Chunk]:
        """Return up to k relevant chunks, or an empty list when nothing matches."""
        if not self._chunks:
            return []
        if self._vectors:
            hits = self._vectors.similarity_search_with_score(question, k=k)
            return [
                self._chunks[doc.metadata["id"] - 1]
                for doc, score in hits
                if score >= self.min_similarity
            ]
        query = tokenize(question)
        needed = min(self.min_overlap, len(set(query)))
        if not needed:
            return []
        scores = self._bm25.get_scores(query)
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [
            self._chunks[i] for i in ranked if len(set(query) & set(self._tokens[i])) >= needed
        ][:k]
