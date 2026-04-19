from pathlib import Path
import os
import tempfile
import wave
import logging
from typing import Optional
from config import PIPER_MODEL_PATH, PIPER_CONFIG_PATH

logger = logging.getLogger("EdgeStudy.TTS")

class TTSEngine:
    """Text-to-speech using Piper (lightweight ONNX-based neural TTS)."""

    def __init__(self):
        self._voice = None

    def load(self) -> None:
        if self._voice is not None:
            return
        try:
            from piper import PiperVoice
        except ImportError:
            logger.warning(
                "piper-tts not installed. TTS will be disabled. "
                "Install with: pip install piper-tts"
            )
            return
        if not PIPER_MODEL_PATH.exists():
            logger.warning(
                "Piper voice model not found at %s. TTS will be disabled. "
                "See DOWNLOAD INSTRUCTIONS in the script header.",
                PIPER_MODEL_PATH,
            )
            return
        logger.info("Loading Piper TTS voice ...")
        self._voice = PiperVoice.load(
            str(PIPER_MODEL_PATH),
            config_path=str(PIPER_CONFIG_PATH) if PIPER_CONFIG_PATH.exists() else None,
        )
        logger.info("Piper TTS loaded.")

    def synthesize(self, text: str) -> Optional[str]:
        """Synthesize speech and return path to a WAV file, or None."""
        self.load()
        if self._voice is None:
            return None
        out_path = os.path.join(tempfile.gettempdir(), "edgestudy_tts.wav")
        with wave.open(out_path, "wb") as wav_file:
            self._voice.synthesize(text, wav_file)
        return out_path
