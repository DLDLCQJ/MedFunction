"""Vector database builder & retriever for infant FFR neurodevelopment clinical literature.

Mirrors `CIcode-main/rag/vectordb.py` with two clean backends:
  1. Dense semantic search via FAISS + `sentence-transformers/all-MiniLM-L6-v2`
  2. Lightweight scikit-learn TF-IDF cosine retriever fallback (zero downloads, works out-of-the-box)

Usage:
    python3 -m rag.vectordb
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from config import Settings

try:
    import faiss  # type: ignore
    from sentence_transformers import SentenceTransformer  # type: ignore

    HAS_FAISS = True
except Exception:
    HAS_FAISS = False


@dataclass
class DocChunk:
    text: str
    source: str
    title: str = ""


def _chunk_text(
    text: str, source: str, title: str = "", chunk_size: int = 680, overlap: int = 100
) -> List[DocChunk]:
    """Split markdown/text cleanly along section headings or overlapping character windows."""
    sections = re.split(r"\n(?=##\s+)", text.strip())
    chunks: List[DocChunk] = []
    for sec in sections:
        sec = sec.strip()
        if not sec:
            continue
        heading = title
        lines = sec.splitlines()
        if lines and lines[0].startswith("#"):
            heading = lines[0].lstrip("#").strip()

        if len(sec) <= chunk_size:
            chunks.append(DocChunk(text=sec, source=source, title=heading))
            continue

        start = 0
        while start < len(sec):
            end = min(len(sec), start + chunk_size)
            piece = sec[start:end].strip()
            if piece:
                chunks.append(DocChunk(text=piece, source=source, title=heading))
            if end == len(sec):
                break
            start = max(0, end - overlap)
    return chunks


def load_corpus_chunks(cfg: Settings) -> List[DocChunk]:
    """Load markdown, text, PubMed JSON abstracts, and optional PDFs from knowledge_base + papers."""
    chunks: List[DocChunk] = []
    dirs = [d for d in (cfg.knowledge_dir, cfg.papers_dir) if d.exists()]

    for folder in dirs:
        for path in sorted(folder.iterdir()):
            if not path.is_file():
                continue
            ext = path.suffix.lower()
            if ext in (".md", ".txt"):
                txt = path.read_text(encoding="utf-8", errors="ignore")
                chunks.extend(_chunk_text(txt, source=path.name, title=path.stem))
            elif ext == ".json":
                try:
                    items = json.loads(path.read_text(encoding="utf-8"))
                    if isinstance(items, list):
                        for item in items:
                            title = str(item.get("title", "")).strip()
                            abstract = str(item.get("abstract", "")).strip()
                            pmid = item.get("pmid", "")
                            year = item.get("year", "")
                            journal = item.get("journal", "")
                            if title and abstract:
                                src = f"PubMed PMID:{pmid} ({year})" if pmid else path.name
                                body = f"{title}. {journal} ({year}).\n{abstract}"
                                chunks.extend(_chunk_text(body, source=src, title=title))
                except Exception:
                    continue
            elif ext == ".pdf":
                try:
                    from pypdf import PdfReader  # type: ignore

                    reader = PdfReader(str(path))
                    full = "\n".join(page.extract_text() or "" for page in reader.pages)
                    if full.strip():
                        chunks.extend(_chunk_text(full, source=path.name, title=path.stem))
                except Exception:
                    continue
    return chunks


class FFRRetriever:
    """Retrieves top-k evidence snippets for infant FFR multi-domain reporting and chatbot Q&A."""

    def __init__(self, cfg: Settings, prefer_faiss: bool = True):
        self.cfg = cfg
        self.chunks: List[DocChunk] = []
        self.backend: str = "tfidf"
        self._vectorizer: Optional[TfidfVectorizer] = None
        self._tfidf_matrix = None
        self._faiss_index = None
        self._embedder = None

        if prefer_faiss and HAS_FAISS and self._try_load_faiss():
            return
        self._build_tfidf()

    def _try_load_faiss(self) -> bool:
        idx_file = self.cfg.vectorstore_dir / "index.faiss"
        meta_file = self.cfg.vectorstore_dir / "chunks.json"
        if not (idx_file.exists() and meta_file.exists()):
            return False
        try:
            self._embedder = SentenceTransformer(self.cfg.embedding_model, device="cpu")
            self._faiss_index = faiss.read_index(str(idx_file))
            raw = json.loads(meta_file.read_text(encoding="utf-8"))
            self.chunks = [DocChunk(**item) for item in raw]
            self.backend = "faiss"
            return True
        except Exception:
            return False

    def _build_tfidf(self) -> None:
        self.chunks = load_corpus_chunks(self.cfg)
        if not self.chunks:
            return
        self._vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=8000)
        self._tfidf_matrix = self._vectorizer.fit_transform([c.text for c in self.chunks])
        self.backend = "tfidf"

    def search(self, query: str, top_k: Optional[int] = None) -> List[Dict]:
        k = min(top_k or self.cfg.rag_top_k, len(self.chunks))
        if k <= 0 or not query.strip():
            return []

        if self.backend == "faiss" and self._faiss_index is not None and self._embedder is not None:
            q_vec = self._embedder.encode([query], normalize_embeddings=True).astype(np.float32)
            scores, idxs = self._faiss_index.search(q_vec, k)
            out = []
            for sc, idx in zip(scores[0], idxs[0]):
                if 0 <= idx < len(self.chunks):
                    c = self.chunks[int(idx)]
                    out.append({"title": c.title, "source": c.source, "text": c.text, "score": round(float(sc), 4)})
            return out

        if self._vectorizer is None or self._tfidf_matrix is None:
            return []
        q_vec = self._vectorizer.transform([query])
        sims = cosine_similarity(q_vec, self._tfidf_matrix).ravel()
        order = np.argsort(sims)[::-1][:k]
        return [
            {
                "title": self.chunks[int(i)].title,
                "source": self.chunks[int(i)].source,
                "text": self.chunks[int(i)].text,
                "score": round(float(sims[int(i)]), 4),
            }
            for i in order
            if sims[int(i)] > 0.0
        ]


def build_index(cfg: Settings) -> str:
    """Build persistent FAISS index (when installed) or save chunk manifest for TF-IDF."""
    chunks = load_corpus_chunks(cfg)
    cfg.vectorstore_dir.mkdir(parents=True, exist_ok=True)
    meta_file = cfg.vectorstore_dir / "chunks.json"
    meta_file.write_text(
        json.dumps([{"text": c.text, "source": c.source, "title": c.title} for c in chunks], indent=2),
        encoding="utf-8",
    )

    if HAS_FAISS and chunks:
        embedder = SentenceTransformer(cfg.embedding_model, device="cpu")
        embs = embedder.encode([c.text for c in chunks], normalize_embeddings=True).astype(np.float32)
        index = faiss.IndexFlatIP(embs.shape[1])
        index.add(embs)
        faiss.write_index(index, str(cfg.vectorstore_dir / "index.faiss"))
        print(f"[RAG] Built FAISS index with {len(chunks)} chunks -> {cfg.vectorstore_dir}")
        return "faiss"

    print(f"[RAG] Saved {len(chunks)} chunks for TF-IDF retriever (install faiss-cpu + sentence-transformers for dense FAISS).")
    return "tfidf"


if __name__ == "__main__":
    build_index(Settings())
