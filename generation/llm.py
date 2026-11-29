
from __future__ import annotations

from google import genai
from google.genai import types

from config import require_gemini_key, settings


def get_client() -> genai.Client:
    return genai.Client(
        api_key=require_gemini_key()
    )


def generate_answer(
    question: str,
    context: str = "",
    history: list[dict] | None = None,
) -> str:
    client = get_client()

    history = history or []

    system_instruction = (
        "You are a helpful, conversational AI assistant. "
        "Give accurate, clear, and useful answers. "
        "Understand follow-up questions using conversation history. "
        "If document context is supplied and contains relevant "
        "information, prioritize it and do not contradict it. "
        "If the context does not contain the answer, use your "
        "general knowledge and clearly distinguish that from "
        "information found in the documents. "
        "Never invent document citations or claim that a fact "
        "came from a document when it did not."
    )

    conversation = []

    for message in history[-10:]:
        role = message.get("role", "")
        content = message.get("content", "")

        if role in ("user", "assistant") and content:
            label = "User" if role == "user" else "Assistant"
            conversation.append(f"{label}: {content}")

    history_text = (
        "\n".join(conversation)
        if conversation
        else "No previous conversation."
    )

    context_text = (
        context.strip()
        if context and context.strip()
        else "No PDF documents or relevant document passages are available."
    )

    user_prompt = f"""
CONVERSATION HISTORY:
{history_text}

DOCUMENT CONTEXT:
{context_text}

CURRENT QUESTION:
{question}

INSTRUCTIONS:
1. Understand the current question in the context of the conversation.
2. If relevant document information is available, use it.
3. If no relevant document information is available, answer normally
   using your general knowledge.
4. Do not pretend that general knowledge came from uploaded PDFs.
5. Give a natural, helpful, conversational response.
"""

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

    if not answer or not answer.strip():
        raise RuntimeError("Gemini returned an empty response.")

    return answer.strip()
