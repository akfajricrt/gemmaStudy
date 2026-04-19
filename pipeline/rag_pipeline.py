"""
RAG Pipeline v2 — Hybrid Search + Reranking + Confidence.

Arsitektur:
  Query → FAISS (semantic) + BM25 (keyword) → RRF Merge → Reranker → Confidence

Perubahan dari versi asli Anda:
  1. Sentence-aware chunking (bukan character-based)
  2. Dual index: FAISS + BM25
  3. Reciprocal Rank Fusion untuk merge
  4. Cross-encoder reranking
  5. Confidence scoring
  6. Bug fix: hapus duplikasi di retrieve()
"""

import faiss
import json
import re
import logging
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional
from datetime import datetime

from config import (
    INDEX_DIR, DOCS_DIR, CHUNK_SIZE, CHUNK_OVERLAP,
    EMBED_MODEL_ID, TOP_K, FINAL_TOP_K,
    SEMANTIC_WEIGHT, BM25_WEIGHT, MIN_SIM_SCORE,
)

from .bm25_retriever import BM25Retriever
from .reranker import CrossEncoderReranker
from .confidence import ConfidenceScorer, ConfidenceResult

logger = logging.getLogger("EdgeStudy.Pipeline")


class RAGPipeline:
    """
    Retrieval-Augmented Generation pipeline v2:
      1. Sentence-aware chunking of documents (txt, md, pdf).
      2. Dual encoding: FAISS (semantic) + BM25 (keyword).
      3. Hybrid retrieval: RRF weighted merge.
      4. Cross-encoder reranking.
      5. Confidence scoring.
    """

    def __init__(self):
        self._embedder = None
        self._index: Optional[faiss.IndexFlatIP] = None
        self._chunks: List[str] = []
        self._metadata: List[dict] = []

        # Komponen baru
        self._bm25 = BM25Retriever()
        self._reranker = CrossEncoderReranker()
        self._confidence_scorer = ConfidenceScorer()

    # == Embedding model ================================================

    def _load_embedder(self):
        if self._embedder is not None:
            return
        from sentence_transformers import SentenceTransformer
        logger.info("Loading embedding model %s ...", EMBED_MODEL_ID)
        self._embedder = SentenceTransformer(EMBED_MODEL_ID, device="cpu")
        logger.info("Embedding model loaded (dim=%d).",
                     self._embedder.get_sentence_embedding_dimension())

    def _embed(self, texts: List[str]) -> np.ndarray:
        """Return L2-normalized embeddings as float32 numpy array."""
        self._load_embedder()
        return self._embedder.encode(texts, normalize_embeddings=True, show_progress_bar=False)

    def _get_embedding_dim(self) -> int:
        self._load_embedder()
        return self._embedder.get_sentence_embedding_dimension()

    # == Document processing (IMPROVED: sentence-aware) ==================

    @staticmethod
    def _extract_text_from_pdf(path: Path) -> str:
        """Extract text from a PDF using PyPDF2."""
        try:
            from PyPDF2 import PdfReader
            reader = PdfReader(str(path))
            pages = [page.extract_text() or "" for page in reader.pages]
            return "\n".join(pages)
        except ImportError:
            logger.warning("PyPDF2 not installed -- skipping %s", path.name)
            return ""

    @staticmethod
    def _chunk_text(text: str, chunk_size: int = CHUNK_SIZE,
                    overlap: int = CHUNK_OVERLAP) -> List[str]:
        """
        IMPROVED: Sentence-aware chunking.

        Berbeda dari versi asli yang memotong di posisi karakter sembarang:
        1. Split teks menjadi kalimat
        2. Gabungkan kalimat sampai mendekati chunk_size
        3. Overlap per-kalimat (bukan per-karakter)

        Ini memastikan setiap chunk berisi kalimat utuh →
        context lebih bermakna untuk retrieval + LLM.
        """
        # Split per kalimat
        sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z\d])', text)

        # Fallback ke character-based jika splitting gagal
        if len(sentences) <= 1 and len(text) > chunk_size:
            return RAGPipeline._chunk_text_simple(text, chunk_size, overlap)

        chunks = []
        current_sentences = []
        current_length = 0

        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue

            if current_length + len(sentence) > chunk_size and current_sentences:
                # Simpan chunk
                chunks.append(" ".join(current_sentences))

                # Overlap: ambil kalimat terakhir sebagai start chunk baru
                overlap_chars = 0
                overlap_sents = []
                for s in reversed(current_sentences):
                    if overlap_chars + len(s) > overlap:
                        break
                    overlap_sents.insert(0, s)
                    overlap_chars += len(s)

                current_sentences = overlap_sents
                current_length = sum(len(s) for s in current_sentences)

            current_sentences.append(sentence)
            current_length += len(sentence)

        if current_sentences:
            chunks.append(" ".join(current_sentences))

        return [c.strip() for c in chunks if c.strip()]

    @staticmethod
    def _chunk_text_simple(text: str, chunk_size: int, overlap: int) -> List[str]:
        """Fallback: character-based chunking (versi asli Anda)."""
        chunks = []
        start = 0
        while start < len(text):
            end = start + chunk_size
            chunks.append(text[start:end])
            start = end - overlap
        return [c.strip() for c in chunks if c.strip()]

    # == Index building =================================================

    def build_index(self) -> int:
        """
        (Re)build FAISS + BM25 index dari semua dokumen di DOCS_DIR.
        Supported: .txt, .md, .pdf
        Returns jumlah chunks yang di-index.
        """
        DOCS_DIR.mkdir(parents=True, exist_ok=True)
        INDEX_DIR.mkdir(parents=True, exist_ok=True)

        all_chunks: List[str] = []
        all_metadata: List[dict] = []

        for fpath in sorted(DOCS_DIR.rglob("*")):
            if fpath.is_dir():
                continue

            text = ""
            if fpath.suffix in {".txt", ".md"}:
                text = fpath.read_text(encoding="utf-8", errors="replace")
            elif fpath.suffix == ".pdf":
                text = self._extract_text_from_pdf(fpath)
            else:
                continue

            if not text.strip():
                continue

            chunks = self._chunk_text(text)
            file_name = fpath.name
            ext = fpath.suffix

            for idx, chunk in enumerate(chunks):
                all_chunks.append(chunk)
                meta = {
                    "chunk_id": f"{ext[1:].upper()}_{file_name}_{idx}",
                    "text": chunk,
                    "source": file_name,
                    "type": ext,
                    "input_date": datetime.now().strftime("%Y-%m-%d"),
                    "is_active": True,
                }
                all_metadata.append(meta)

            logger.info("  Chunked %s -> %d chunks", file_name, len(chunks))

        if not all_chunks:
            logger.warning("No documents found in %s. Index will be empty.", DOCS_DIR)
            dim = self._get_embedding_dim()
            index = faiss.IndexFlatIP(dim)
            faiss.write_index(index, str(INDEX_DIR / "faiss.index"))
            self._save_store([], [])
            return 0

        # -- Build FAISS --
        logger.info("Encoding %d chunks for FAISS ...", len(all_chunks))
        embeddings = self._embed(all_chunks)

        dim = embeddings.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(embeddings.astype(np.float32))
        faiss.write_index(index, str(INDEX_DIR / "faiss.index"))

        # -- Build BM25 (NEW) --
        logger.info("Building BM25 index ...")
        self._bm25.build_index(all_chunks, all_metadata)

        # -- Save metadata --
        self._save_store(all_chunks, all_metadata)
        logger.info("Index built: %d chunks (FAISS + BM25) saved to %s",
                     len(all_chunks), INDEX_DIR)
        return len(all_chunks)

    # == Storage ========================================================

    def _save_store(self, chunks: List[str], metadata: List[dict]) -> None:
        data_to_save = {"chunks": chunks, "metadata": metadata}
        with open(INDEX_DIR / "doc_store.json", "w", encoding="utf-8") as f:
            json.dump(data_to_save, f, indent=4, ensure_ascii=False)

    def _load_store(self) -> None:
        store_path = INDEX_DIR / "doc_store.json"
        if not store_path.exists():
            self._chunks, self._metadata = [], []
            return
        with open(store_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            self._chunks = data.get("chunks", [])
            self._metadata = data.get("metadata", [])

    def _ensure_index_loaded(self) -> None:
        """Lazy-load FAISS index + metadata."""
        if self._index is not None:
            return
        index_path = INDEX_DIR / "faiss.index"
        if not index_path.exists():
            logger.warning("No FAISS index found. Run --build-index first.")
            return
        self._index = faiss.read_index(str(index_path))
        self._load_store()
        logger.info("FAISS index loaded: %d vectors.", self._index.ntotal)

    # == Retrieval (NEW: Hybrid + Reranking + Confidence) ===============

    def retrieve(self, query: str, top_k: int = TOP_K
                 ) -> List[Tuple[str, str, float, dict, float]]:
        """
        Full retrieval pipeline:
          1. FAISS semantic search
          2. BM25 keyword search
          3. RRF hybrid merge
          4. Cross-encoder reranking

        Returns:
            List of (chunk_text, source, hybrid_score, metadata, reranker_score)
        """
        self._ensure_index_loaded()

        if self._index is None or self._index.ntotal == 0:
            return []

        # Step 1: FAISS
        faiss_results = self._faiss_retrieve(query, top_k=top_k * 2)

        # Step 2: BM25
        bm25_results = self._bm25.retrieve(query, top_k=top_k * 2)

        # Step 3: Hybrid merge (RRF)
        hybrid = self._hybrid_merge(faiss_results, bm25_results, top_k=top_k)

        if not hybrid:
            return []

        # Step 4: Reranking
        reranked = self._reranker.rerank(query, hybrid, top_k=FINAL_TOP_K)

        return reranked

    def retrieve_with_confidence(self, query: str, top_k: int = TOP_K
                                 ) -> Tuple[List, ConfidenceResult]:
        """Retrieve + compute confidence score."""
        results = self.retrieve(query, top_k)
        confidence = self._confidence_scorer.compute(query, results)
        return results, confidence

    # -- FAISS sub-retriever --

    def _faiss_retrieve(self, query: str, top_k: int) -> List[Tuple[int, float]]:
        """Raw FAISS retrieval. Returns [(chunk_index, cosine_score), ...]"""
        q_emb = self._embed([query]).astype(np.float32)
        k = min(top_k, self._index.ntotal)
        scores, indices = self._index.search(q_emb, k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if 0 <= idx < len(self._metadata):
                results.append((int(idx), float(score)))
        return results

    # -- Hybrid Merge (RRF) --

    def _hybrid_merge(
        self,
        faiss_results: List[Tuple[int, float]],
        bm25_results: List[Tuple[str, str, float, dict]],
        top_k: int,
    ) -> List[Tuple[str, str, float, dict]]:
        """
        Reciprocal Rank Fusion (RRF):
          RRF(d) = w_semantic / (k + rank_faiss) + w_bm25 / (k + rank_bm25)

        Lebih robust daripada weighted average karena tidak sensitif
        terhadap perbedaan skala score FAISS vs BM25.
        """
        k = 60  # RRF constant

        chunk_scores = {}

        # FAISS scores
        for rank, (idx, score) in enumerate(
            sorted(faiss_results, key=lambda x: x[1], reverse=True)
        ):
            chunk_scores[idx] = {
                "faiss_rank": rank + 1, "faiss_score": score,
                "bm25_rank": None, "bm25_score": 0.0,
            }

        # BM25 scores → match ke chunk index
        for rank, (text, src, score, meta) in enumerate(
            sorted(bm25_results, key=lambda x: x[2], reverse=True)
        ):
            cidx = self._find_chunk_index(text, src)
            if cidx is None:
                continue
            if cidx in chunk_scores:
                chunk_scores[cidx]["bm25_rank"] = rank + 1
                chunk_scores[cidx]["bm25_score"] = score
            else:
                chunk_scores[cidx] = {
                    "faiss_rank": None, "faiss_score": 0.0,
                    "bm25_rank": rank + 1, "bm25_score": score,
                }

        # Compute RRF
        max_rank = len(faiss_results) + len(bm25_results) + 1
        rrf_scored = []
        for idx, sc in chunk_scores.items():
            fr = sc["faiss_rank"] or max_rank
            br = sc["bm25_rank"] or max_rank
            rrf = SEMANTIC_WEIGHT / (k + fr) + BM25_WEIGHT / (k + br)
            rrf_scored.append((idx, rrf, sc))

        rrf_scored.sort(key=lambda x: x[1], reverse=True)

        results = []
        for idx, rrf, raw in rrf_scored[:top_k]:
            if idx < len(self._metadata):
                meta = self._metadata[idx]
                results.append((
                    meta.get("text", self._chunks[idx]),
                    meta.get("source", "unknown"),
                    rrf,
                    {**meta,
                     "faiss_score": raw["faiss_score"],
                     "bm25_score": raw["bm25_score"],
                     "rrf_score": rrf},
                ))

        logger.info("Hybrid merge: %d FAISS + %d BM25 → %d candidates",
                     len(faiss_results), len(bm25_results), len(results))
        return results

    def _find_chunk_index(self, text: str, source: str) -> Optional[int]:
        """Find chunk index by text+source matching."""
        for i, meta in enumerate(self._metadata):
            if meta.get("source") == source and meta.get("text") == text:
                return i
        prefix = text[:100]
        for i, meta in enumerate(self._metadata):
            if meta.get("source") == source and meta.get("text", "").startswith(prefix):
                return i
        return None

    # == Legacy: simple retrieve (backward compatible) ==================

    def retrieve_simple(self, query: str, top_k: int = TOP_K
                        ) -> List[Tuple[str, str, float, dict]]:
        """Original retrieve tanpa hybrid/reranking (for backward compat)."""
        self._ensure_index_loaded()
        if self._index is None or self._index.ntotal == 0:
            return []

        q_emb = self._embed([query]).astype(np.float32)
        scores, indices = self._index.search(q_emb, min(top_k, self._index.ntotal))

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self._metadata):
                continue
            item = self._metadata[idx]
            results.append((item["text"], item["source"], float(score), item))
        return results