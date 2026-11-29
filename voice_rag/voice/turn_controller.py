"""VAD-gated barge-in with context preservation."""
import time

from silero_vad import load_silero_vad, VADIterator

_vad = load_silero_vad()
_vad_iter = VADIterator(_vad, threshold=0.5, min_silence_duration_ms=200)

MIN_BARGE_MS = 150


class TurnController:
    def __init__(self, stop_tts, cancel_llm):
        self.stop_tts = stop_tts
        self.cancel_llm = cancel_llm
        self.speaking = False
        self.speech_start = None
        self.interrupted = None
        self.current_utterance = ""

    def on_agent_speech_start(self, utterance):
        self.speaking = True
        self.current_utterance = utterance

    def on_agent_speech_end(self):
        self.speaking = False
        self.current_utterance = ""

    def on_vad_frame(self, audio_frame, sample_rate: int = 16000):
        if not self.speaking:
            return None
        event = _vad_iter(audio_frame, return_seconds=False)
        if not event:
            return None

        if "start" in event:
            self.speech_start = time.perf_counter()
        elif "end" in event and self.speech_start:
            duration_ms = (time.perf_counter() - self.speech_start) * 1000
            if duration_ms >= MIN_BARGE_MS:
                self.interrupted = {"utterance": self.current_utterance}
                self.cancel_llm()
                self.stop_tts()
                self.speaking = False
                self.speech_start = None
                return self.interrupted
        return None
