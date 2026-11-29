
from __future__ import annotations

from google import genai
from google.genai import types

from config import require_gemini_key, settings


def get_client() -> genai.Client:
    return genai.Client(
        api_key=require_gemini_key()
    )


def generate_answer(question: str, context: str) -> str:
    client = get_client()

    system_instruction = (
        "You are a helpful document question-answering assistant. "
        "Answer using the supplied context. If the context does not "
        "contain the answer, say that the documents do not provide "
        "enough information. Do not invent citations or facts."
    )

    user_prompt = (
        f"DOCUMENT CONTEXT:\n{context}\n\n"
        f"QUESTION:\n{question}\n\n"
        "Give a clear, concise answer. Mention uncertainty where "
        "the context is incomplete."
    )

    response = client.models.generate_content(
        model=settings.llm_model,
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=settings.temperature,
            max_output_tokens=settings.max_tokens,
        ),
    )

    answer = response.text

    if not answer:
        raise RuntimeError("Gemini returned an empty response.")

    return answer.strip()
