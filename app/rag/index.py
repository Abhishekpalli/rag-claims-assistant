"""Document ingestion, chunking and hybrid (dense + BM25) retrieval.

- Loaders: .md / .txt / .pdf (per page)
- Chunking: split on markdown headings first, then paragraphs, packing to ~max_chars with overlap;
  every chunk keeps its source file, section heading and page
- Dense retrieval: pluggable embedder. Default is TF-IDF + truncated SVD (LSA), which runs offline;
  set EMBEDDINGS=sentence-transformers to use a local transformer model (all-MiniLM-L6-v2)
- Sparse retrieval: BM25
- Fusion: reciprocal rank fusion (RRF) of both rankings
- Persistence: the index pickles to disk, so ingestion runs once
"""
from __future__ import annotations

import os
import pickle
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi


@dataclass
class Chunk:
    id: int
    text: str
    source: str
    section: str = ""
    page: int | None = None

    def cite(self) -> str:
        loc = f", p.{self.page}" if self.page else ""
        sec = f" § {self.section}" if self.section else ""
        return f"{self.source}{sec}{loc}"


def load_documents(folder: str | Path) -> list[tuple[str, str, int | None]]:
    """Returns (source, text, page) tuples."""
    out = []
    for p in sorted(Path(folder).glob("**/*")):
        suf = p.suffix.lower()
        if suf in (".md", ".txt"):
            out.append((p.name, p.read_text(), None))
        elif suf == ".pdf":
            from pypdf import PdfReader

            for i, page in enumerate(PdfReader(p).pages, 1):
                out.append((p.name, page.extract_text() or "", i))
    return out


_HEADING = re.compile(r"^(#{1,6})\s+(.*)$", re.M)


def chunk_text(source: str, text: str, page: int | None = None, max_chars: int = 900,
               overlap: int = 150) -> list[Chunk]:
    # 1) split into (section, body) by markdown headings
    sections: list[tuple[str, str]] = []
    last, title = 0, ""
    for m in _HEADING.finditer(text):
        if text[last:m.start()].strip():
            sections.append((title, text[last:m.start()].strip()))
        title, last = m.group(2).strip(), m.end()
    if text[last:].strip():
        sections.append((title, text[last:].strip()))

    # 2) pack paragraphs into chunks of ~max_chars with a character overlap
    chunks: list[Chunk] = []
    for sec, body in sections:
        paras = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
        buf = ""
        for para in paras:
            if buf and len(buf) + len(para) + 1 > max_chars:
                chunks.append(Chunk(0, buf, source, sec, page))
                buf = buf[-overlap:] + " " + para
            else:
                buf = f"{buf}\n{para}".strip()
            while len(buf) > max_chars * 1.5:  # one huge paragraph
                chunks.append(Chunk(0, buf[:max_chars], source, sec, page))
                buf = buf[max_chars - overlap:]
        if buf:
            chunks.append(Chunk(0, buf, source, sec, page))
    return chunks


class LSAEmbedder:
    """TF-IDF + SVD: a small, offline dense embedding fit on the corpus itself."""
    name = "tfidf-lsa"

    def fit(self, texts: list[str]) -> "LSAEmbedder":
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
        X = self.vec.fit_transform(texts)
        k = max(2, min(128, X.shape[0] - 1, X.shape[1] - 1))
        self.svd = TruncatedSVD(n_components=k, random_state=0).fit(X)
        return self

    def encode(self, texts: list[str]) -> np.ndarray:
        return self.svd.transform(self.vec.transform(texts))


class STEmbedder:
    name = "sentence-transformers/all-MiniLM-L6-v2"

    def fit(self, texts):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer("all-MiniLM-L6-v2")
        return self

    def encode(self, texts):
        return self.model.encode(texts, normalize_embeddings=True)


def _norm(m: np.ndarray) -> np.ndarray:
    return m / np.clip(np.linalg.norm(m, axis=1, keepdims=True), 1e-9, None)


def _tok(s: str) -> list[str]:
    return re.findall(r"[a-z0-9$]+", s.lower())


@dataclass
class Hit:
    chunk: Chunk
    score: float            # fused RRF score
    dense: float            # cosine similarity
    rank: int = 0


@dataclass
class Index:
    chunks: list[Chunk] = field(default_factory=list)

    @classmethod
    def build(cls, folder: str | Path, embedder=None) -> "Index":
        idx = cls()
        for source, text, page in load_documents(folder):
            idx.chunks.extend(chunk_text(source, text, page))
        for i, c in enumerate(idx.chunks):
            c.id = i
        texts = [f"{c.section}\n{c.text}" for c in idx.chunks]
        if embedder is None:
            embedder = STEmbedder() if os.getenv("EMBEDDINGS") == "sentence-transformers" else LSAEmbedder()
        idx.embedder = embedder.fit(texts)
        idx.vectors = _norm(np.asarray(idx.embedder.encode(texts), dtype=np.float32))
        idx.bm25 = BM25Okapi([_tok(t) for t in texts])
        return idx

    def search(self, query: str, k: int = 5, rrf_k: int = 60) -> list[Hit]:
        q = _norm(np.asarray(self.embedder.encode([query]), dtype=np.float32))[0]
        dense = self.vectors @ q
        sparse = self.bm25.get_scores(_tok(query))
        fused = np.zeros(len(self.chunks))
        for scores in (dense, sparse):
            for rank, i in enumerate(np.argsort(-scores)):
                fused[i] += 1.0 / (rrf_k + rank + 1)
        order = np.argsort(-fused)[:k]
        return [Hit(self.chunks[i], float(fused[i]), float(dense[i]), r + 1) for r, i in enumerate(order)]

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: str | Path) -> "Index":
        with open(path, "rb") as f:
            return pickle.load(f)
