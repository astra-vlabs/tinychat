"""End-to-end check of all four models against a running Shamwari server.

Usage:  .venv\\Scripts\\python scripts\\smoke_test.py [image_path]

TTS -> STT is tested as a round trip: Piper speaks a sentence, Whisper transcribes it back.
"""
import base64
import json
import os
import sys
import time
from pathlib import Path

import httpx

BASE = f"http://127.0.0.1:{os.getenv('SHAMWARI_PORT', 8000)}"
OUT = Path(__file__).resolve().parent.parent / "logs"


def timed(label, fn):
    t = time.time()
    result = fn()
    print(f"  ({label}: {time.time() - t:.2f}s)")
    return result


def chat(client, messages, image=None):
    reply, vision = "", None
    with client.stream("POST", f"{BASE}/api/chat", json={"messages": messages, "image": image}) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            ev = json.loads(line)
            if ev["type"] == "delta":
                reply += ev["text"]
            elif ev["type"] == "vision":
                vision = ev["text"]
            elif ev["type"] == "error":
                raise RuntimeError(ev["text"])
    return reply, vision


def main():
    OUT.mkdir(exist_ok=True)
    client = httpx.Client(timeout=180)

    print("== health")
    print(" ", client.get(f"{BASE}/api/health").json())

    print("== text generation")
    reply, _ = timed("llm", lambda: chat(client, [{"role": "user", "content": "In one sentence, what is the capital of France?"}]))
    print("  reply:", reply)
    assert "paris" in reply.lower(), "LLM answer should mention Paris"

    print("== text-to-speech")
    sentence = "The quick brown fox jumps over the lazy dog."
    wav = timed("tts", lambda: client.post(f"{BASE}/api/tts", json={"text": sentence}).content)
    (OUT / "tts_sample.wav").write_bytes(wav)
    assert wav[:4] == b"RIFF", "TTS should return a WAV file"
    print(f"  wrote logs/tts_sample.wav ({len(wav) / 1024:.0f} KB)")

    print("== speech-to-text (transcribing the TTS output)")
    res = timed("stt", lambda: client.post(f"{BASE}/api/stt", files={"file": ("speech.wav", wav, "audio/wav")}).json())
    print("  transcript:", res)
    assert "fox" in res["text"].lower(), "STT should recover the spoken sentence"

    if len(sys.argv) > 1:
        print("== vision")
        img = Path(sys.argv[1])
        data_url = f"data:image/jpeg;base64,{base64.b64encode(img.read_bytes()).decode()}"
        reply, vision = timed("vlm+llm", lambda: chat(client, [{"role": "user", "content": "What animals are in this picture?"}], data_url))
        print("  vision model:", vision)
        print("  chat reply:  ", reply)
        assert vision, "vision model should describe the image"

    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
