"""
Configuration for EdgeStudy v2 Agentic Pipeline
================================================
All Jetson Orin Nano 8GB constraints and tunable parameters.
"""

from pathlib import Path

# ============================================================
# HARDWARE CONSTRAINTS (Jetson Orin Nano 8GB)
# ============================================================

JETSON_MEMORY_LIMIT_GB = 7.0           # Leave 1GB for OS
JETSON_LATENCY_BUDGET_S = 2.0          # Per iteration target
JETSON_TOTAL_LATENCY_BUDGET_S = 8.0    # 4 iterations × 2s
JETSON_POWER_BUDGET_W = 15.0           # Sustained power target
JETSON_ENERGY_BUDGET_WH_PER_ITER = 5.0 / 3600  # ~5W * 2s

# ============================================================
# AGENTIC LOOP PARAMETERS
# ============================================================

MAX_EXPANSION_ITERATIONS = 4           # Hard cap on loop iterations
MIN_EXPANSION_ITERATIONS = 1           # At least one decompose+retrieve
CONFIDENCE_STOP_THRESHOLD = 0.85       # Stop early if confidence high
SATURATION_THRESHOLD = 0.05            # Stop if confidence not improving
MAX_SUB_QUERIES = 4                    # Cap decomposition complexity
TOP_K_PER_SUB_QUERY = 3                # Retrieval depth per sub-query
MAX_CITATION_EXPANSION_PER_ITER = 3    # New chunks from citation chase

# ============================================================
# RETRIEVAL PARAMETERS (inherited from v1)
# ============================================================

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
TOP_K_INITIAL = 5
FINAL_TOP_K = 3
MIN_SIMILARITY_SCORE = 0.30
SEMANTIC_WEIGHT = 0.60
BM25_WEIGHT = 0.40
RRF_K = 60

# ============================================================
# RERANKER PARAMETERS
# ============================================================

RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RERANKER_BATCH_SIZE = 8
RERANKER_USE_TENSORRT = True           # Enable TRT acceleration on Jetson
RERANKER_PRECISION = "fp16"            # "fp32" | "fp16" | "int8"

# ============================================================
# CONFIDENCE SCORING
# ============================================================

CONFIDENCE_RELEVANCE_WEIGHT = 0.50
CONFIDENCE_COVERAGE_WEIGHT = 0.25
CONFIDENCE_CONSISTENCY_WEIGHT = 0.25
CONFIDENCE_HIGH = 0.75
CONFIDENCE_MEDIUM = 0.50

# ============================================================
# LLM PARAMETERS
# ============================================================

LLM_MODEL_PATH = "models/gemma-4-E2B-it-Q4_K_S.gguf"
LLM_CONTEXT_SIZE = 2048
LLM_MAX_TOKENS_DECOMPOSE = 300
LLM_MAX_TOKENS_GENERATE = 600
LLM_TEMPERATURE_DECOMPOSE = 0.1        # Low temp for structured output
LLM_TEMPERATURE_GENERATE = 0.3         # Slight creativity for writing

# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DOCUMENTS_DIR = DATA_DIR / "documents"
INDEX_DIR = DATA_DIR / "indexes"
BENCHMARK_DATASET_PATH = DATA_DIR / "benchmarks" / "aquaculture_100.json"
RESULTS_DIR = PROJECT_ROOT / "results"

# ============================================================
# LOGGING
# ============================================================

LOG_LEVEL = "INFO"
LOG_FILE = PROJECT_ROOT / "logs" / "edgestudy_v2.log"
