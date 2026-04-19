from pathlib import Path
import os
import logging

# ---------------------------------------------------------------------------
# Configuration -- adjust paths and parameters to match your hardware
# ---------------------------------------------------------------------------

# BASE_DIR = Path(os.environ.get("EDGESTUDY_DATA", "./edge_study_data"))
BASE_DIR = Path("/home/jetson/myProject/gemmaStudy/edge_study_data")
MODELS_DIR = BASE_DIR / "models"
DOCS_DIR = BASE_DIR / "documents"
INDEX_DIR = BASE_DIR / "index"

# LLM settings
LLM_GGUF_PATH = MODELS_DIR / "gemma-4-E2B-it-Q4_K_S.gguf"
LLM_CONTEXT_LENGTH = 2048  # context window size (tokens)
LLM_THREADS = 4            # CPU threads for inference
LLM_GPU_LAYERS = 14        # set > 0 if your device has GPU support

# Embedding model (downloaded automatically by sentence-transformers)
EMBED_MODEL_ID = "/home/jetson/myProject/gemmaStudy/models/all-MiniLM-L6-v2"

# Whisper STT settings
WHISPER_MODEL_SIZE = "tiny"  # "tiny" (~75 MB) or "base" (~150 MB)
WHISPER_DEVICE = "cpu"       # "cpu" or "cuda"
WHISPER_COMPUTE = "int8"     # "int8" for edge, "float16" for GPU

# Piper TTS settings
PIPER_MODEL_PATH = MODELS_DIR / "piper" / "en_US-lessac-medium.onnx"
PIPER_CONFIG_PATH = MODELS_DIR / "piper" / "en_US-lessac-medium.onnx.json"

# ---------------------------------------------------------------------------
# RAG settings (UPDATED — tuned to reduce hallucination)
# ---------------------------------------------------------------------------
CONTEXT_CHAR_LIMIT = 1500
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
TOP_K = 5
FINAL_TOP_K = 3
MIN_SIM_SCORE = 0.30
MAX_GENERATION_TOKENS = 512

# ---------------------------------------------------------------------------
# Hybrid Search Settings (NEW)
# ---------------------------------------------------------------------------
SEMANTIC_WEIGHT = 0.60
BM25_WEIGHT = 0.40

# ---------------------------------------------------------------------------
# Reranker Settings (NEW)
# ---------------------------------------------------------------------------
RERANKER_ENABLED = True
RERANKER_MODEL_ID = "/home/jetson/myProject/gemmaStudy/models/ms-marco-MiniLM-L-6-v2"
# Jika belum download lokal, pakai HuggingFace path:
# RERANKER_MODEL_ID = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RERANKER_MIN_SCORE = 0.10  # minimum reranker score untuk diterima

# ---------------------------------------------------------------------------
# Confidence Score Settings (NEW)
# ---------------------------------------------------------------------------
CONFIDENCE_HIGH = 0.75     # score >= ini → HIGH confidence
CONFIDENCE_MEDIUM = 0.50   # score >= ini → MEDIUM confidence
                           # score < MEDIUM → LOW confidence

# ---------------------------------------------------------------------------
# Evaluation Settings (NEW)
# ---------------------------------------------------------------------------
EVAL_OUTPUT_DIR = BASE_DIR / "evaluations"
EVAL_LLM_JUDGE = True      # gunakan LLM sebagai judge untuk faithfulness

# Fine-tuning defaults
FINETUNE_BASE_MODEL = str(MODELS_DIR / "TinyLlama-Base")
FINETUNE_OUTPUT_DIR = str(BASE_DIR / "lora_adapter")

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger("EdgeStudy")