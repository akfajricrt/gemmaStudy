import logging
from config import WHISPER_MODEL_SIZE, WHISPER_DEVICE, WHISPER_COMPUTE

logger = logging.getLogger("EdgeStudy.STT")
class STTEngine:
    """Speech-to-text using faster-whisper (CTranslate2-based Whisper)."""

    def __init__(self):
        self._model = None

    def load(self) -> None:
        if self._model is not None:
            return
        from faster_whisper import WhisperModel
        logger.info("Loading Whisper %s model ...", WHISPER_MODEL_SIZE)
        self._model = WhisperModel(
            WHISPER_MODEL_SIZE,
            device=WHISPER_DEVICE,
            compute_type=WHISPER_COMPUTE,
        )
        logger.info("Whisper loaded.")

    def transcribe(self, audio_path: str) -> str:
        """Transcribe an audio file to text."""
        self.load()
        segments, _info = self._model.transcribe(audio_path, beam_size=1)
        return " ".join(seg.text.strip() for seg in segments)

