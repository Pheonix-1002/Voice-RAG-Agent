cat > scripts/test_gemini_llm.py <<'EOF'
from __future__ import annotations

from generation.llm import generate_answer


def main() -> None:
    print("Testing Gemini LLM...")

    answer = generate_answer(
        "What is retrieval-augmented generation?",
        "Retrieval-augmented generation retrieves relevant external information "
        "and supplies it to a language model to ground its answer.",
    )

    print("\nGemini response:\n", answer)


if __name__ == "__main__":
    main()
EOF