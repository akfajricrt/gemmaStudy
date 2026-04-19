import logging
from config import LLM_GGUF_PATH, LLM_THREADS, LLM_GPU_LAYERS, MAX_GENERATION_TOKENS

logger = logging.getLogger("EdgeStudy.LLM")


class LLMEngine:
    """Wrapper around llama-cpp-python for GGUF model inference."""

    def __init__(self):
        self._model = None

    def load(self) -> None:
        """Lazy-load the GGUF model to save memory until first use."""
        if self._model is not None:
            return
        from llama_cpp import Llama
        if not LLM_GGUF_PATH.exists():
            raise FileNotFoundError(
                f"LLM GGUF file not found at {LLM_GGUF_PATH}. "
                "See DOWNLOAD INSTRUCTIONS in the script header."
            )
        logger.info("Loading LLM from %s ...", LLM_GGUF_PATH)
        self._model = Llama(
            model_path=str(LLM_GGUF_PATH),
            n_ctx=2048,
            n_threads=LLM_THREADS,
            n_gpu_layers=-1,
            n_batch=128,
            f16_kv=True,
            verbose=False,
        )
        logger.info("LLM loaded.")

    def generate(self, prompt: str, max_tokens: int = MAX_GENERATION_TOKENS) -> str:
        """Generate a completion for the given prompt."""
        self.load()
        output = self._model(
            prompt,
            max_tokens=max_tokens,
            temperature=0.2,
            top_p=0.9,
            stop=["</s>", "<|user|>", "<|system|>"],
            echo=False,
        )
        return output["choices"][0]["text"].strip()