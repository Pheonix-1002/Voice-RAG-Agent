
import sys
from pathlib import Path

# Add project root to Python's module search path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from generation.llm import generate_answer

answer = generate_answer(
    question="What is artificial intelligence?",
    context=(
        "Artificial intelligence is the ability of machines "
        "to perform tasks that typically require human intelligence."
    ),
)

print("\nGemini response:")
print(answer)
