"""ASR entity guard: detect high-stakes entities and flag low-confidence ones."""
import spacy

_nlp = spacy.load("en_core_web_sm")
HIGH_STAKES = {"PRODUCT", "ORG", "PERSON", "GPE", "FAC", "CARDINAL"}


def extract_high_stakes(transcript):
    return [e.text for e in _nlp(transcript).ents if e.label_ in HIGH_STAKES]


def needs_confirmation(transcript, word_confidences, threshold: float = 0.90):
    """Return entities whose component words had ASR confidence below threshold."""
    entities = extract_high_stakes(transcript)
    if not entities or not word_confidences:
        return []
    low = {w.lower() for w, c in word_confidences if c < threshold}
    return [e for e in entities if any(tok.lower() in low for tok in e.split())]
