"""Two-checkpoint safety: input guard before retrieval, output guard before TTS."""
import re

from presidio_analyzer import AnalyzerEngine

_analyzer = AnalyzerEngine()
_INJECTION = re.compile(r"(ignore (all|previous)|system prompt|jailbreak)", re.I)
_BLOCK_PII = {"US_SSN", "CREDIT_CARD", "US_PASSPORT"}


def input_guard(transcript):
    if _INJECTION.search(transcript):
        return False, "I can't help with that request."
    try:
        results = _analyzer.analyze(text=transcript, language="en")
    except Exception:
        results = []
    for r in results:
        if r.entity_type in _BLOCK_PII:
            return False, "I can't process that kind of personal information."
    return True, transcript


def output_guard(response, chunks):
    """Every cited chunk must exist in the retrieved set."""
    cited = re.findall(r"\[([\w_\-]+)\]", response)
    retrieved = {c["id"] for c in chunks}
    unsupported = [c for c in cited if c not in retrieved and c != "no_answer"]
    if unsupported:
        return False, "I don't have enough information to answer that reliably."
    return True, response
