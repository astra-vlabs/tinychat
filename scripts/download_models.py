"""Download the four Shamwari models (~1.9 GB total) into ./models.

Usage:  .venv\\Scripts\\python scripts\\download_models.py
"""
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

MODELS = Path(__file__).resolve().parent.parent / "models"


def main():
    print("[1/4] Text generation: Qwen2.5-1.5B-Instruct Q4_K_M (~1.1 GB)")
    hf_hub_download("Qwen/Qwen2.5-1.5B-Instruct-GGUF", "qwen2.5-1.5b-instruct-q4_k_m.gguf", local_dir=MODELS / "llm")

    print("[2/4] Vision: SmolVLM-500M-Instruct Q8_0 + projector (~0.55 GB)")
    for f in ("SmolVLM-500M-Instruct-Q8_0.gguf", "mmproj-SmolVLM-500M-Instruct-Q8_0.gguf"):
        hf_hub_download("ggml-org/SmolVLM-500M-Instruct-GGUF", f, local_dir=MODELS / "vision")

    print("[3/4] Speech-to-text: faster-whisper base (~145 MB)")
    snapshot_download("Systran/faster-whisper-base", local_dir=MODELS / "stt" / "faster-whisper-base",
                      allow_patterns=["config.json", "model.bin", "tokenizer.json", "vocabulary.txt"])

    print("[4/4] Text-to-speech: Piper en_US-lessac-medium (~63 MB)")
    for f in ("en_US-lessac-medium.onnx", "en_US-lessac-medium.onnx.json"):
        hf_hub_download("rhasspy/piper-voices", f"en/en_US/lessac/medium/{f}", local_dir=MODELS / "tts")

    print("Done.")


if __name__ == "__main__":
    sys.exit(main())
