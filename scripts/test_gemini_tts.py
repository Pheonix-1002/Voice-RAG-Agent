
from pathlib import Path

from voice.gemini_tts import generate_speech


def main() -> None:
    text = (
        "Hello! Welcome to your Voice RAG Agent. "
        "I can answer questions using your uploaded documents."
    )

    print("Generating speech using Gemini...")

    audio = generate_speech(text)

    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)

    output_file = output_dir / "gemini_tts_test.wav"
    output_file.write_bytes(audio)

    print(f"Speech generated successfully: {output_file}")
    print(f"Audio size: {len(audio)} bytes")


if __name__ == "__main__":
    main()
