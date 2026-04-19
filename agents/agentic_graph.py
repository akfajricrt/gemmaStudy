"""
EdgeStudy v2: Agentic Adaptive RAG Pipeline
============================================
LangGraph state machine implementing iterative expansion loops with:
- Query decomposition (RefChain-style)
- Hybrid retrieval (existing FAISS+BM25)
- Citation chasing (forward/backward expansion)
- Multi-signal confidence-based stopping
- Jetson-optimized constraints (latency <2s/iter, memory <8GB)

Designed for: NVIDIA Jetson Orin Nano 8GB
Domain: Shrimp aquaculture research literature
"""

from __future__ import annotations

import time
import json
import re
import logging
from dataclasses import dataclass, field
from typing import TypedDict, List, Dict, Optional, Literal, Annotated
from enum import Enum

from langgraph.graph import StateGraph, END

# ============================================================
# FIX 1: Import nama class yang BENAR dari kode v1 Anda
# ============================================================
from pipeline.rag_pipeline import RAGPipeline          # bukan HybridRAGPipeline
from pipeline.confidence import ConfidenceScorer, ConfidenceResult
from pipeline.reranker import CrossEncoderReranker
from engines.llm_engine import LLMEngine               # bukan TinyLlamaEngine

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ============================================================
# STATE DEFINITION
# ============================================================

class AgentState(TypedDict):
    """State carried across all nodes in the agentic graph."""

    # User input
    original_query: str
    domain_context: str

    # Decomposition output
    sub_queries: List[str]
    decomposition_strategy: str

    # Retrieval state (accumulated across iterations)
    retrieved_chunks: List[Dict]
    seen_sources: List[str]

    # Iteration tracking
    iteration: int
    max_iterations: int

    # Confidence & quality
    confidence_history: List[float]
    coverage_score: float

    # Performance budget
    elapsed_time_s: float
    latency_per_iteration: List[float]

    # Final output
    final_answer: str
    citations_used: List[str]
    stop_reason: str


# ============================================================
# ENUMS FOR DECISION ROUTING
# ============================================================

class ExpansionDecision(str, Enum):
    CONTINUE_EXPAND = "continue_expand"
    STOP_CONFIDENT = "stop_confident"
    STOP_BUDGET = "stop_budget"
    STOP_SATURATED = "stop_saturated"


# ============================================================
# AGENT CONFIGURATION
# ============================================================
# FIX 3: Hardcode defaults di sini, tidak perlu import dari config
#         Anda tetap bisa tambahkan ke config.py nanti kalau mau.

  
@dataclass
class JetsonBudget:
    """Hard constraints for Jetson Orin Nano 8GB."""
    max_latency_per_iter_s: float = 5.0     # dari 2.0 → 5.0
    max_total_latency_s: float = 30.0       # dari 8.0 → 30.0
    max_memory_gb: float = 7.0
    max_iterations: int = 4
    confidence_threshold: float = 0.85
    saturation_threshold: float = 0.05


# ============================================================
# NODE 1: QUERY DECOMPOSITION AGENT
# ============================================================

class QueryDecomposer:
    """
    Decomposes complex queries into atomic sub-queries.
    Three strategies: atomic, comparative, causal.
    """

    DECOMPOSITION_PROMPT = (
        "<|system|>\n"
        "You are a research query decomposition expert in {domain}.\n"
        "Given a complex query, break it into 2-4 atomic sub-queries.\n"
        "Respond ONLY with valid JSON.\n"
        "</s>\n"
        "<|user|>\n"
        "Original query: {query}\n\n"
        "Output format:\n"
        '{{"strategy": "atomic", "sub_queries": ["query1", "query2"], '
        '"rationale": "brief explanation"}}\n'
        "</s>\n"
        "<|assistant|>\n"
    )

    def __init__(self, llm_engine: LLMEngine):     # FIX 2: LLMEngine
        self.llm = llm_engine

    def decompose(self, query: str, domain: str = "shrimp aquaculture") -> Dict:
        prompt = self.DECOMPOSITION_PROMPT.format(query=query, domain=domain)

        # FIX 2: Panggil generate() sesuai signature LLMEngine Anda
        response = self.llm.generate(prompt)

        try:
            json_start = response.find('{')
            json_end = response.rfind('}') + 1
            if json_start == -1 or json_end <= json_start:
                raise ValueError("No JSON found in response")

            result = json.loads(response[json_start:json_end])

            if not isinstance(result.get("sub_queries"), list):
                raise ValueError("Missing sub_queries list")
            if len(result["sub_queries"]) > 4:
                result["sub_queries"] = result["sub_queries"][:4]

            return result

        except (json.JSONDecodeError, ValueError) as e:
            logger.warning(f"Decomposition failed: {e}. Using fallback.")
            return self._heuristic_decompose(query)

    def _heuristic_decompose(self, query: str) -> Dict:
        """Fallback when LLM JSON parsing fails."""
        connectors = [' and ', ' with ', ' using ', ' for ', ' in ']
        sub_queries = [query]

        for conn in connectors:
            if conn in query.lower():
                parts = query.lower().split(conn)
                if len(parts) >= 2:
                    sub_queries = [p.strip() for p in parts if p.strip()]
                    break

        return {
            "strategy": "atomic",
            "sub_queries": sub_queries[:4],
            "rationale": "Heuristic split (LLM decomposition unavailable)"
        }


# ============================================================
# NODE 2: CITATION EXPANDER
# ============================================================

class CitationExpander:
    """
    Backward citation chasing from high-confidence chunks.
    Extracts [Author, Year] patterns and re-queries the index.
    """

    def __init__(self, pipeline: RAGPipeline):       # FIX 1: RAGPipeline
        self.pipeline = pipeline

    def expand_from_seeds(
        self,
        seed_chunks: List[Dict],
        seen_sources: List[str],
        max_new: int = 3
    ) -> List[Dict]:
        new_chunks = []
        cited_refs = set()

        citation_pattern = r'\[([A-Z][a-z]+(?:\s+et\s+al\.?)?,?\s*\d{4}|[\d,\s\-]+)\]'

        for chunk in seed_chunks:
            matches = re.findall(citation_pattern, chunk.get("text", ""))
            cited_refs.update(matches)

        for ref in list(cited_refs)[:max_new]:
            # FIX 1: retrieve() returns list of tuples, not dicts
            results = self.pipeline.retrieve(query=ref, top_k=2)
            for r in results:
                # r = (chunk_text, source, hybrid_score, metadata, reranker_score)
                source = r[1]
                if source not in seen_sources:
                    new_chunks.append({
                        "text": r[0],
                        "source": source,
                        "score": r[4],      # reranker_score
                        "expansion_source": "citation_chase",
                    })
                    seen_sources.append(source)

        return new_chunks


# ============================================================
# SHARED PIPELINE INSTANCE (avoid re-loading models per node)
# ============================================================

_shared_pipeline: Optional[RAGPipeline] = None
_shared_llm: Optional[LLMEngine] = None
_shared_scorer: Optional[ConfidenceScorer] = None


def _get_pipeline() -> RAGPipeline:
    global _shared_pipeline
    if _shared_pipeline is None:
        _shared_pipeline = RAGPipeline()
    return _shared_pipeline


def _get_scorer() -> ConfidenceScorer:
    global _shared_scorer
    if _shared_scorer is None:
        _shared_scorer = ConfidenceScorer()
    return _shared_scorer

def _get_llm() -> LLMEngine:
    global _shared_llm
    if _shared_llm is None:
        _shared_llm = LLMEngine()
    return _shared_llm


# ============================================================
# NODE FUNCTIONS
# ============================================================

def node_decompose(state: AgentState) -> Dict:
    """Step 1: Decompose original query into sub-queries."""
    start = time.time()

    decomposer = QueryDecomposer(_get_llm())
    result = decomposer.decompose(
        query=state["original_query"],
        domain=state["domain_context"]
    )

    elapsed = time.time() - start
    logger.info(f"[DECOMPOSE] {len(result['sub_queries'])} sub-queries in {elapsed:.2f}s")

    return {
        "sub_queries": result["sub_queries"],
        "decomposition_strategy": result["strategy"],
        "elapsed_time_s": state.get("elapsed_time_s", 0) + elapsed,
        "iteration": 0,
        "retrieved_chunks": [],
        "seen_sources": [],
        "confidence_history": [],
        "latency_per_iteration": [],
    }


def node_retrieve(state: AgentState) -> Dict:
    """Step 2: Hybrid retrieval for each sub-query."""
    start = time.time()

    pipeline = _get_pipeline()
    new_chunks = []

    for sub_q in state["sub_queries"]:
        # FIX 1: retrieve() returns tuples, convert to dicts for state
        results = pipeline.retrieve(query=sub_q, top_k=3)
        for r in results:
            # r = (chunk_text, source, hybrid_score, metadata, reranker_score)
            source = r[1]
            if source not in state.get("seen_sources", []):
                new_chunks.append({
                    "text": r[0],
                    "source": source,
                    "score": r[4],          # reranker_score
                    "metadata": r[3],
                    "sub_query": sub_q,
                    "iteration": state["iteration"],
                })

    new_sources = state.get("seen_sources", []) + [c["source"] for c in new_chunks]

    elapsed = time.time() - start
    logger.info(f"[RETRIEVE iter={state['iteration']}] {len(new_chunks)} new chunks in {elapsed:.2f}s")

    return {
        "retrieved_chunks": state.get("retrieved_chunks", []) + new_chunks,
        "seen_sources": list(set(new_sources)),
        "elapsed_time_s": state["elapsed_time_s"] + elapsed,
    }


def node_expand_citations(state: AgentState) -> Dict:
    """Step 3: Citation chasing from high-confidence chunks."""
    start = time.time()

    recent_chunks = [c for c in state["retrieved_chunks"]
                     if c.get("iteration") == state["iteration"]]
    recent_chunks.sort(key=lambda x: x.get("score", 0), reverse=True)
    seeds = recent_chunks[:3]

    if not seeds:
        return {"elapsed_time_s": state["elapsed_time_s"]}

    expander = CitationExpander(_get_pipeline())
    new_chunks = expander.expand_from_seeds(
        seed_chunks=seeds,
        seen_sources=state["seen_sources"].copy(),
        max_new=3,
    )

    # Tag iteration for tracking
    for c in new_chunks:
        c["iteration"] = state["iteration"]

    elapsed = time.time() - start
    logger.info(f"[EXPAND iter={state['iteration']}] +{len(new_chunks)} from citations in {elapsed:.2f}s")

    return {
        "retrieved_chunks": state["retrieved_chunks"] + new_chunks,
        "seen_sources": state["seen_sources"] + [c["source"] for c in new_chunks],
        "elapsed_time_s": state["elapsed_time_s"] + elapsed,
    }


def node_assess_confidence(state: AgentState) -> Dict:
    """Step 4: Compute multi-signal confidence."""
    start = time.time()

    scorer = _get_scorer()
    iter_chunks = [c for c in state["retrieved_chunks"]
                   if c.get("iteration") == state["iteration"]]

    if not iter_chunks:
        confidence = 0.0
        coverage = 0.0
    else:
        # FIX 4: Convert dict chunks → tuple format that compute() expects
        # compute() expects: List[(chunk_text, source, hybrid_score, metadata, reranker_score)]
        formatted_results = [
            (
                c["text"],
                c["source"],
                c.get("score", 0.0),          # hybrid_score placeholder
                c.get("metadata", {}),
                c.get("score", 0.0),           # reranker_score
            )
            for c in iter_chunks
        ]

        result = scorer.compute(
            query=state["original_query"],
            results=formatted_results,
        )
        confidence = result.overall_score
        coverage = result.coverage_score

    elapsed = time.time() - start
    logger.info(f"[ASSESS iter={state['iteration']}] confidence={confidence:.3f} coverage={coverage:.3f}")

    return {
        "confidence_history": state["confidence_history"] + [confidence],
        "coverage_score": coverage,
        "elapsed_time_s": state["elapsed_time_s"] + elapsed,
        "latency_per_iteration": state["latency_per_iteration"] + [elapsed],
    }


def node_decide(state: AgentState) -> Dict:
    """Step 5: Decide whether to continue expansion or stop."""
    budget = JetsonBudget()
    iteration = state["iteration"]
    confidence_hist = state["confidence_history"]
    elapsed = state["elapsed_time_s"]

    if confidence_hist and confidence_hist[-1] >= budget.confidence_threshold:
        reason = f"Confidence {confidence_hist[-1]:.2f} >= {budget.confidence_threshold}"
    elif elapsed >= budget.max_total_latency_s:
        reason = f"Latency {elapsed:.1f}s >= budget {budget.max_total_latency_s}s"
    elif iteration >= budget.max_iterations - 1:
        reason = f"Reached max iterations ({budget.max_iterations})"
    elif len(confidence_hist) >= 2:
        delta = confidence_hist[-1] - confidence_hist[-2]
        if delta < budget.saturation_threshold:
            reason = f"Saturated: delta {delta:.3f} < {budget.saturation_threshold}"
        else:
            reason = ""  # Continue
    else:
        reason = ""  # First iteration, continue

    logger.info(f"[DECIDE iter={iteration}] {'STOP: ' + reason if reason else 'CONTINUE'}")

    return {
        "iteration": iteration + 1,
        "stop_reason": reason,
    }


def node_generate_final(state: AgentState) -> Dict:
    """Step 6: Final answer synthesis from all retrieved chunks."""
    start = time.time()

    llm = _get_llm()

    # Build context from all retrieved chunks (deduplicated by source)
    seen_texts = set()
    context_parts = []
    citations = []

    for chunk in state["retrieved_chunks"]:
        text = chunk["text"]
        if text[:100] not in seen_texts:  # Deduplicate
            seen_texts.add(text[:100])
            context_parts.append(f"[Source: {chunk['source']}]\n{text}")
            citations.append(chunk["source"])

    # Batasi context agar tidak melebihi context window TinyLlama
    context = ""
    for part in context_parts[:5]:
        # Potong tiap chunk max 300 karakter
        trimmed = part[:300]
        if len(context) + len(trimmed) > 1500:  # Hard limit ~400 tokens
            break
        context += trimmed + "\n\n---\n\n"

    # FIX 2: Use TinyLlama chat template (same as core.py)
    # Anti-hallucination: kalau tidak ada chunks, tolak jawab
    if not context_parts:
        return {
            "final_answer": (
                "I cannot answer this query because no relevant documents "
                "were found in the knowledge base. Please:\n"
                "1. Upload relevant research papers about this topic\n"
                "2. Run: python main.py --build-index\n"
                "3. Try again"
            ),
            "citations_used": [],
            "elapsed_time_s": state["elapsed_time_s"],
        }
    prompt = (
        "<|system|>\n"
        f"You are an academic writing assistant for {state['domain_context']}.\n"
        "Answer using ONLY the context. Cite sources. Do NOT fabricate.\n"
        "</s>\n"
        "<|user|>\n"
        f"Question: {state['original_query']}\n\n"
        f"CONTEXT:\n{context}\n"
        "</s>\n"
        "<|assistant|>\n"
    )

    answer = llm.generate(prompt)
    elapsed = time.time() - start

    logger.info(f"[GENERATE] Final answer in {elapsed:.2f}s")

    return {
        "final_answer": answer,
        "citations_used": list(set(citations)),
        "elapsed_time_s": state["elapsed_time_s"] + elapsed,
    }


# ============================================================
# CONDITIONAL EDGE
# ============================================================

def should_continue(state: AgentState) -> Literal["expand", "generate"]:
    """Route: continue expansion or generate final answer."""
    if state.get("stop_reason"):
        return "generate"
    return "expand"


# ============================================================
# GRAPH CONSTRUCTION
# ============================================================

def build_agentic_graph() -> StateGraph:
    """Construct the LangGraph state machine."""

    graph = StateGraph(AgentState)

    graph.add_node("decompose", node_decompose)
    graph.add_node("retrieve", node_retrieve)
    graph.add_node("expand_citations", node_expand_citations)
    graph.add_node("assess", node_assess_confidence)
    graph.add_node("decide", node_decide)
    graph.add_node("generate", node_generate_final)

    graph.set_entry_point("decompose")
    graph.add_edge("decompose", "retrieve")
    graph.add_edge("retrieve", "expand_citations")
    graph.add_edge("expand_citations", "assess")
    graph.add_edge("assess", "decide")

    graph.add_conditional_edges(
        "decide",
        should_continue,
        {
            "expand": "retrieve",
            "generate": "generate",
        }
    )

    graph.add_edge("generate", END)

    return graph.compile()


# ============================================================
# MAIN INTERFACE
# ============================================================

class EdgeStudyAgenticAssistant:
    """High-level interface for the agentic system."""

    # def __init__(self):
    #     self.graph = build_agentic_graph()
    # TAMBAHKAN llm_engine dan pipeline di sini
    def __init__(self, llm_engine: LLMEngine, pipeline: RAGPipeline, scorer=None):
        # Set global variable supaya node-node lain bisa pake model yang sama
        global _shared_llm, _shared_pipeline, _shared_scorer
        _shared_llm = llm_engine
        _shared_pipeline = pipeline
        if scorer is not None:
            _shared_scorer = scorer
        
        # Baru compile graph-nya
        self.graph = build_agentic_graph()

    # def query(
    #     self,
    #     question: str,
    #     domain: str = "shrimp aquaculture",
    #     max_iterations: int = 4,
    # ) -> Dict:
    def query(self, question: str, domain: str = "shrimp aquaculture", max_iterations: int = 4) -> Dict:
        """Run a complete agentic query with adaptive expansion."""

        initial_state: AgentState = {
            "original_query": question,
            "domain_context": domain,
            "sub_queries": [],
            "decomposition_strategy": "",
            "retrieved_chunks": [],
            "seen_sources": [],
            "iteration": 0,
            "max_iterations": max_iterations,
            "confidence_history": [],
            "coverage_score": 0.0,
            "elapsed_time_s": 0.0,
            "latency_per_iteration": [],
            "final_answer": "",
            "citations_used": [],
            "stop_reason": "",
        }

        # Di dalam class EdgeStudyAgenticAssistant.query()
        final_state = self.graph.invoke(initial_state)

        # Ambil skor terakhir yang valid dari list history
        confidence_history = final_state.get("confidence_history", [])
        final_confidence = confidence_history[-1] if confidence_history else 0.0

        return {
            "answer": final_state["final_answer"],
            "citations": final_state["citations_used"],
            "iterations_used": final_state["iteration"],
            "stop_reason": final_state["stop_reason"],
            "total_latency_s": final_state["elapsed_time_s"],
            "confidence": final_confidence,            # TAMBAHKAN INI agar dibaca skrip benchmark
            "confidence_trajectory": confidence_history, # Tetap simpan ini untuk analisis paper
            "sub_queries": final_state["sub_queries"],
        }


# ============================================================
# EXAMPLE USAGE
# ============================================================

if __name__ == "__main__":
    assistant = EdgeStudyAgenticAssistant()

    result = assistant.query(
        question="multimodal federated learning for shrimp disease detection",
        domain="shrimp aquaculture",
        max_iterations=3,
    )

    print(f"\n{'='*60}")
    print(f"AGENTIC RAG RESULT")
    print(f"{'='*60}")
    print(f"Iterations used: {result['iterations_used']}")
    print(f"Stop reason: {result['stop_reason']}")
    print(f"Total latency: {result['total_latency_s']:.2f}s")
    print(f"Confidence trajectory: {result['confidence_trajectory']}")
    print(f"\nSub-queries explored:")
    for i, sq in enumerate(result['sub_queries'], 1):
        print(f"  {i}. {sq}")
    print(f"\nCitations used: {len(result['citations'])}")
    print(f"\nFinal answer:\n{result['answer'][:500]}...")