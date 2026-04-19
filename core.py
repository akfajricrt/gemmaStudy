"""
EdgeStudy Academic Writing Assistant — core.py

Tiga mode utama:
  1. draft(topic, section)    — Tulis paragraf paper berdasarkan dokumen
  2. paraphrase(text)         — Perbaiki grammar & gaya akademik
  3. review(topic)            — Literature review dari PDF koleksi user
  + ask(question)             — Q&A biasa (backward compatible)

Anti-hallucination guardrails aktif di semua mode.
"""

import logging
from typing import Optional, Tuple

from engines.llm_engine import LLMEngine
from pipeline.rag_pipeline import RAGPipeline
from pipeline.confidence import ConfidenceResult, ConfidenceScorer
from engines.stt_engine import STTEngine
from engines.tts_engine import TTSEngine
from system_prompt import build_system_prompt, get_identity_response
from config import MIN_SIM_SCORE, TOP_K

logger = logging.getLogger("EdgeStudy.Core")


class EdgeStudyAssistant:
    """Academic writing assistant for shrimp aquaculture research."""

    def __init__(self):
        self.llm = LLMEngine()
        self.stt = STTEngine()
        self.tts = TTSEngine()
        self.rag = RAGPipeline()

    # ==================================================================
    # MODE 1: DRAFT — Bantu menulis paragraf paper
    # ==================================================================

    def draft(self, topic: str, section: str = "general",
              show_confidence: bool = True) -> str:
        """
        Generate academic paragraph(s) berdasarkan dokumen yang ada.

        Args:
            topic: Topik yang ingin ditulis (e.g. "effect of salinity on growth")
            section: Bagian paper (introduction, methods, results, discussion)
            show_confidence: Tampilkan confidence score

        Returns:
            Paragraf akademik + confidence info
        """
        results, confidence = self.rag.retrieve_with_confidence(topic, top_k=TOP_K)
        filtered = [r for r in results if r[4] >= MIN_SIM_SCORE]

        system_msg = build_system_prompt(mode="draft")

        if filtered:
            context_block = self._format_context(filtered)

            section_instruction = ""
            if section == "introduction":
                section_instruction = (
                    "Write an INTRODUCTION paragraph that: establishes the research "
                    "context, identifies the problem/gap, and hints at the study's purpose. "
                    "Use present tense for established knowledge."
                )
            elif section == "methods":
                section_instruction = (
                    "Write a METHODS paragraph that: describes procedures clearly "
                    "and reproducibly. Use past tense. Include specific parameters "
                    "and conditions mentioned in the context."
                )
            elif section == "results":
                section_instruction = (
                    "Write a RESULTS paragraph that: presents findings objectively "
                    "without interpretation. Use past tense. Reference specific "
                    "data and observations from the context."
                )
            elif section == "discussion":
                section_instruction = (
                    "Write a DISCUSSION paragraph that: interprets findings in "
                    "relation to existing literature from the context. Compare and "
                    "contrast with other studies. Acknowledge limitations."
                )

            user_msg = (
                f"TASK: Write academic paragraph(s) about: {topic}\n"
                f"\n{section_instruction}\n"
                f"\nUse ONLY the following research context. Do NOT fabricate "
                f"any data, statistics, or citations.\n"
                f"\nCONTEXT:\n{context_block}\n"
                f"\nWrite publication-ready paragraph(s) in formal academic English."
            )
        else:
            user_msg = self._no_context_message(
                f"write about '{topic}'",
                "drafting"
            )

        answer = self._generate(system_msg, user_msg)

        if show_confidence:
            return f"{confidence.to_display_string()}\n\n{answer}"
        return answer

    # ==================================================================
    # MODE 2: PARAPHRASE — Perbaiki grammar & gaya akademik
    # ==================================================================

    def paraphrase(self, text: str, show_confidence: bool = False) -> str:
        """
        Improve academic writing: fix grammar, paraphrase, elevate style.

        Args:
            text: Teks asli yang ingin diperbaiki
            show_confidence: Biasanya False karena tidak perlu retrieval

        Returns:
            Teks yang sudah diperbaiki + daftar perubahan
        """
        system_msg = build_system_prompt(mode="paraphrase")

        # Paraphrase TIDAK perlu retrieval — langsung proses teks
        user_msg = (
            f"Please improve the following academic text for publication "
            f"in a peer-reviewed shrimp aquaculture journal.\n"
            f"\nPreserve all factual content and meaning. Fix grammar, "
            f"improve clarity, and elevate to formal academic English.\n"
            f"\nORIGINAL TEXT:\n{text}\n"
            f"\nProvide:\n"
            f"1. REVISED: (the improved version)\n"
            f"2. CHANGES: (brief list of key changes made)"
        )

        return self._generate(system_msg, user_msg)

    # ==================================================================
    # MODE 3: REVIEW — Literature review dari PDF koleksi
    # ==================================================================

    def review(self, topic: str, show_confidence: bool = True) -> str:
        """
        Generate literature review section berdasarkan dokumen.

        Berbeda dari draft(): review mensintesis MULTIPLE sources secara
        tematik, bukan hanya menulis dari satu konteks.

        Args:
            topic: Topik literature review
            show_confidence: Tampilkan confidence score

        Returns:
            Literature review paragraf + confidence
        """
        # Ambil lebih banyak chunks untuk lit review (butuh multiple sources)
        results, confidence = self.rag.retrieve_with_confidence(
            topic, top_k=max(TOP_K, 7)
        )
        filtered = [r for r in results if r[4] >= MIN_SIM_SCORE]

        system_msg = build_system_prompt(mode="review")

        if filtered:
            context_block = self._format_context(filtered)

            # Hitung unique sources untuk instruksi
            sources = list(dict.fromkeys(r[1] for r in filtered))

            user_msg = (
                f"TASK: Write a literature review section about: {topic}\n"
                f"\nYou have context from {len(sources)} source(s): "
                f"{', '.join(sources)}\n"
                f"\nINSTRUCTIONS:\n"
                f"- Synthesize thematically, NOT paper-by-paper\n"
                f"- Identify agreements, contradictions, and gaps\n"
                f"- Use (Source: filename) for every claim\n"
                f"- End with research gaps that justify further study\n"
                f"- Do NOT fabricate any citations or findings\n"
                f"\nCONTEXT:\n{context_block}\n"
                f"\nWrite a synthesized literature review in formal academic English."
            )
        else:
            user_msg = self._no_context_message(
                f"review literature about '{topic}'",
                "literature review"
            )

        answer = self._generate(system_msg, user_msg)

        if show_confidence:
            return f"{confidence.to_display_string()}\n\n{answer}"
        return answer

    # ==================================================================
    # MODE 4: ASK — Q&A biasa (backward compatible)
    # ==================================================================

    def ask(self, question: str,
            system_message: Optional[str] = None,
            show_confidence: bool = True) -> str:
        """
        Answer a question using RAG pipeline (backward compatible).
        """
        results, confidence = self.rag.retrieve_with_confidence(
            question, top_k=TOP_K
        )
        filtered = [r for r in results if r[4] >= MIN_SIM_SCORE]

        system_msg = system_message if system_message else build_system_prompt(mode="qa")

        if filtered:
            context_block = self._format_context(filtered)
            user_msg = (
                f"Answer the question ONLY using the context below. "
                f"If the context does not contain enough information, say so.\n"
                f"\nCONTEXT:\n{context_block}\n"
                f"\nQUESTION: {question}\n"
                f"\nProvide a clear answer with (Source: filename) attribution."
            )
        else:
            user_msg = self._no_context_message(question, "answering")

        answer = self._generate(system_msg, user_msg)

        if show_confidence:
            return f"{confidence.to_display_string()}\n\n{answer}"
        return answer

    def ask_raw(self, question: str,
                system_message: Optional[str] = None
                ) -> Tuple[str, ConfidenceResult, list]:
        """Raw ask for evaluation — returns (answer, confidence, results)."""
        results, confidence = self.rag.retrieve_with_confidence(
            question, top_k=TOP_K
        )
        filtered = [r for r in results if r[4] >= MIN_SIM_SCORE]
        system_msg = system_message if system_message else build_system_prompt(mode="qa")

        if filtered:
            context_block = self._format_context(filtered)
            user_msg = (
                f"Answer ONLY using context. Say so if insufficient.\n"
                f"\nCONTEXT:\n{context_block}\n\nQUESTION: {question}"
            )
        else:
            user_msg = self._no_context_message(question, "answering")

        answer = self._generate(system_msg, user_msg)
        return answer, confidence, results

    # ==================================================================
    # Internal Helpers
    # ==================================================================

    def _generate(self, system_msg: str, user_msg: str) -> str:
        """Generate response using TinyLlama chat template."""
        prompt = (
            f"<|system|>\n{system_msg}</s>\n"
            f"<|user|>\n{user_msg}</s>\n"
            f"<|assistant|>\n"
        )
        return self.llm.generate(prompt)

    @staticmethod
    def _format_context(results: list) -> str:
        """Format retrieved results menjadi context block."""
        parts = []
        for i, (chunk, src, hybrid_score, meta, reranker_score) in enumerate(results):
            parts.append(
                f"[Document {i+1}: {src}] (relevance: {reranker_score:.2f})\n{chunk}"
            )
        return "\n\n---\n\n".join(parts)

    @staticmethod
    def _no_context_message(task: str, mode: str) -> str:
        """Anti-hallucination: pesan saat tidak ada context relevan."""
        return (
            f"The user wants to {task}.\n\n"
            f"However, NO relevant documents were found in the knowledge base.\n\n"
            f"You MUST respond ONLY with:\n"
            f"'I cannot assist with {mode} on this topic because no relevant "
            f"documents were found in the knowledge base. Please:\n"
            f"1. Upload relevant research papers, textbooks, or notes\n"
            f"2. Rebuild the index (FAISS + BM25)\n"
            f"3. Try again with a more specific topic'\n\n"
            f"Do NOT attempt to write from your own knowledge. "
            f"Do NOT fabricate any content."
        )

    # ==================================================================
    # Speech (unchanged)
    # ==================================================================

    def transcribe_audio(self, audio_path: str) -> str:
        return self.stt.transcribe(audio_path)

    def speak(self, text: str) -> Optional[str]:
        return self.tts.synthesize(text)