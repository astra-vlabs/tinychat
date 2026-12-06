"""Loads and runs the four models.

- LLM and VLM run as llama.cpp `llama-server` subprocesses (GPU via Vulkan), spoken to over
  their OpenAI-compatible HTTP API.
- Whisper (STT) and Piper (TTS) run in-process.
"""
import base64
import io
import json
import os
import re
import struct
import subprocess
import time
import tempfile
import threading
import wave
import zlib
from pathlib import Path

import httpx

from . import config


def _gradient_png(size: int = 64) -> bytes:
    """A small generated PNG, used to warm up the vision encoder without shipping an image."""
    raw = b"".join(b"\x00" + bytes(c for x in range(size) for c in (x * 4, y * 4, 128)) for y in range(size))

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    ihdr = struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


def pick_device() -> str:
    """Return the llama.cpp device to use, preferring a discrete GPU over an iGPU."""
    if config.LLAMA_DEVICE:
        return config.LLAMA_DEVICE
    out = subprocess.run([str(config.LLAMA_SERVER), "--list-devices"], capture_output=True, text=True).stdout
    devices = re.findall(r"^\s*(\w+\d+):\s*(.+)$", out, re.M)
    for name, desc in devices:
        if re.search(r"nvidia|geforce|rtx|radeon rx|arc a", desc, re.I):
            return name
    return devices[0][0] if devices else "none"


class LlamaServer:
    """A llama-server subprocess serving one model."""

    def __init__(self, name: str, port: int, args: list[str]):
        self.name, self.port, self.args = name, port, args
        self.proc: subprocess.Popen | None = None
        self.url = f"http://127.0.0.1:{port}"

    def start(self, device: str):
        config.LOGS.mkdir(exist_ok=True)
        log = open(config.LOGS / f"{self.name}.log", "w", encoding="utf-8")
        cmd = [str(config.LLAMA_SERVER), "--host", "127.0.0.1", "--port", str(self.port), "--device", device, *self.args]
        if device != "none":
            cmd += ["-ngl", "99"]
        # Shares our console on purpose: Ctrl+C / closing the window also stops the llama servers.
        self.proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)

    def wait_ready(self, timeout: float = 120):
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"{self.name} server exited; see logs/{self.name}.log")
            try:
                if httpx.get(f"{self.url}/health", timeout=2).status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            time.sleep(0.5)
        raise TimeoutError(f"{self.name} server not ready after {timeout}s")

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(10)
            except subprocess.TimeoutExpired:
                self.proc.kill()


class Sidecar:
    """Lazy, persistent torch helper process (Ndebele speech). Absent => features report 'not installed'."""
    def __init__(self):
        self.proc = None
        self.lock = threading.Lock()

    @property
    def available(self) -> bool:
        return Path(config.SIDECAR_PYTHON).exists()

    def call(self, req: dict) -> dict:
        if not self.available:
            raise RuntimeError("The Ndebele speech helper isn't installed")
        with self.lock:
            if self.proc is None or self.proc.poll() is not None:
                self.proc = subprocess.Popen(
                    [str(config.SIDECAR_PYTHON), "-X", "utf8", str(Path(__file__).with_name("sidecar_worker.py"))],
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8", bufsize=1,
                    env={**os.environ, "HF_HOME": str(config.SIDECAR_HF_HOME), "HF_HUB_DISABLE_SYMLINKS_WARNING": "1"})
            self.proc.stdin.write(json.dumps(req) + chr(10)); self.proc.stdin.flush()
            line = self.proc.stdout.readline()
        if not line:
            self.proc = None
            raise RuntimeError("Ndebele speech helper stopped (out of memory?)")
        res = json.loads(line)
        if not res.get("ok"):
            raise RuntimeError(res.get("error", "helper failed"))
        return res

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()


class Models:
    def __init__(self):
        self.llm = LlamaServer("llm", config.LLM_PORT, ["-m", str(config.LLM_MODEL), "-c", str(config.LLM_CTX)])
        self.vlm = LlamaServer("vlm", config.VLM_PORT, ["-m", str(config.VLM_MODEL), "--mmproj", str(config.VLM_MMPROJ), "-c", "4096"])
        # Optional Shona/Ndebele chat model, started only if its file is present (see config.LANGUAGES).
        self.whisper = None
        self.whisper_sn = None   # Shona speech-to-text, optional
        self.voice = None
        self.sidecar = Sidecar()   # Ndebele speech + Shona voice
        self.mt = Sidecar()        # translation, separate so chat never queues behind speech
        self._mt_cache = {}
        self.device = "none"

    def load(self):
        for p in (config.LLAMA_SERVER, config.LLM_MODEL, config.VLM_MODEL, config.VLM_MMPROJ, config.STT_MODEL, config.TTS_VOICE):
            if not Path(p).exists():
                raise FileNotFoundError(f"Missing {p} - run `python scripts/download_models.py` first")
        self.device = pick_device()
        print(f"[shamwari] llama.cpp device: {self.device}")
        self.llm.start(self.device)
        self.vlm.start(self.device)

        # Load the in-process models while the llama servers boot.
        from faster_whisper import WhisperModel
        from piper import PiperVoice
        self.whisper = WhisperModel(str(config.STT_MODEL), device=config.STT_DEVICE, compute_type=config.STT_COMPUTE)
        self.voice = PiperVoice.load(str(config.TTS_VOICE))
        if config.STT_MODEL_SN.exists():
            self.whisper_sn = WhisperModel(str(config.STT_MODEL_SN), device=config.STT_DEVICE, compute_type=config.STT_COMPUTE)

        threading.Thread(target=self._warm, daemon=True).start()   # load translation while the servers boot
        self.llm.wait_ready()
        self.vlm.wait_ready()
        t = time.time()
        self.warmup()
        print(f"[shamwari] all models ready (warmup {time.time() - t:.1f}s)")

    def warmup(self):
        """Vulkan compiles GPU shaders the first time it sees each batch size, which made the first
        messages take 10-20 s. Pay that cost here instead, with prompts of a few different lengths."""
        def ask(server, content):
            body = {"messages": [{"role": "user", "content": content}], "max_tokens": 4}
            httpx.post(f"{server.url}/v1/chat/completions", json=body, timeout=300).raise_for_status()

        for prompt in ("Hi", "Explain how a bicycle works. " * 8, "Tell me about the history of computing. " * 60):
            ask(self.llm, prompt)
            ask(self.vlm, prompt)
        image = "data:image/png;base64," + base64.b64encode(_gradient_png()).decode()
        ask(self.vlm, [{"type": "image_url", "image_url": {"url": image}}, {"type": "text", "text": "Describe."}])

    def _warm(self):
        try:
            if self.mt.available:
                self.translate(["Hello"], "en", "sn")
        except Exception as e:
            print(f"[shamwari] translation warm-up skipped: {e}")

    def close(self):
        self.llm.stop()
        self.vlm.stop()
        self.sidecar.stop()
        self.mt.stop()

    def languages(self) -> dict:
        """Which parts work for each language, shown in the UI."""
        return {
            "en": {"chat": True, "stt": True, "tts": True},
            "sn": {"chat": self.sidecar.available, "stt": bool(self.whisper_sn), "tts": self.sidecar.available},
            "nd": {"chat": self.sidecar.available, "stt": self.sidecar.available, "tts": self.sidecar.available},
        }

    # ---- text generation -------------------------------------------------------------------
    async def chat_deltas(self, messages: list[dict], tools: list[dict] | None = None, lang: str = "en", **params):
        """Yield raw streaming deltas ({"content": ...} and/or {"tool_calls": [...]}) from the LLM."""
        server = self.llm
        body = {"messages": messages, "stream": True, "temperature": 0.7, "max_tokens": 1024,
                "chat_template_kwargs": config.LLM_TEMPLATE_KWARGS, **params}
        if tools:
            body["tools"] = tools
        async with httpx.AsyncClient(timeout=None) as client:
            async with client.stream("POST", f"{server.url}/v1/chat/completions", json=body) as r:
                if r.status_code >= 400:
                    detail = (await r.aread()).decode(errors="replace")[:300]
                    raise RuntimeError(f"text model returned HTTP {r.status_code}: {detail}")
                async for line in r.aiter_lines():
                    if not line.startswith("data: ") or line == "data: [DONE]":
                        continue
                    choices = json.loads(line[6:]).get("choices") or [{}]
                    delta = choices[0].get("delta") or {}
                    if delta.get("content") or delta.get("tool_calls"):
                        yield delta

    def translate(self, texts: list[str], src: str, tgt: str) -> list[str]:
        """Translate via NLLB in the helper; results are cached so a long chat never re-translates its history."""
        keys = [(src, tgt, t.strip()) for t in texts]
        todo = [k[2] for k in keys if k[2] and k not in self._mt_cache]
        if todo:
            for t, out in zip(todo, self.mt.call({"op": "mt", "texts": todo, "src": src, "tgt": tgt})["texts"]):
                self._mt_cache[(src, tgt, t)] = out
                self._mt_cache[(tgt, src, out.strip())] = t      # so the reverse direction is free later
            if len(self._mt_cache) > 2000:
                self._mt_cache.clear()
        return [self._mt_cache.get(k, k[2]) for k in keys]

    async def chat_translated(self, messages: list[dict], lang: str):
        """Shona/Ndebele chat: translate the conversation to English, answer with the English model,
        translate each finished sentence back. Far better than a 1B multilingual model."""
        from starlette.concurrency import run_in_threadpool
        history = [m for m in messages if m["role"] in ("user", "assistant")][-4:]
        english = await run_in_threadpool(self.translate, [m["content"] for m in history], lang, "en")
        convo = [{"role": "system", "content": config.SYSTEM_PROMPT + " Reply in at most 3 short sentences, plain text, no lists."}]
        convo += [{"role": m["role"], "content": t} for m, t in zip(history, english)]
        buf, said_en, said_tgt, n = "", [], [], 0
        splitter = re.compile(r"[.!?](?:\s+)")

        async def emit(sentence):
            out = (await run_in_threadpool(self.translate, [sentence], "en", lang))[0]
            said_en.append(sentence); said_tgt.append(out)
            return out + " "

        async for delta in self.chat_deltas(convo, max_tokens=180):
            if not delta.get("content"):
                continue
            buf += delta["content"]
            while n < 3 and (m := splitter.search(buf)):
                sent, buf = buf[:m.end()].strip(), buf[m.end():]
                if sent:
                    n += 1
                    yield await emit(sent)
            if n >= 3:
                break
        if n < 3 and buf.strip():
            yield (await emit(buf.strip())).rstrip()
        # the UI stores the reply as the concatenated deltas, so remember it for next turn's history
        if said_tgt:
            self._mt_cache[(lang, "en", " ".join(said_tgt).strip())] = " ".join(said_en).strip()

    async def chat_stream(self, messages: list[dict], lang: str = "en"):
        """Yield text deltas from the LLM."""
        async for delta in self.chat_deltas(messages, lang=lang):
            if delta.get("content"):
                yield delta["content"]

    # ---- vision ----------------------------------------------------------------------------
    async def describe_image(self, data_url: str, question: str = "", intro: str = "") -> str:
        prompt = f"{intro} " if intro else ""
        prompt += "Describe this image in 2-4 sentences and list the main objects you can see."
        if question:
            prompt += f" Then answer briefly: {question}"
        body = {
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": data_url}},
                {"type": "text", "text": prompt},
            ]}],
            "temperature": 0.2,
            "max_tokens": 200,
        }
        async with httpx.AsyncClient(timeout=120) as client:
            r = await client.post(f"{self.vlm.url}/v1/chat/completions", json=body)
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"].strip()

    # ---- speech-to-text --------------------------------------------------------------------
    def transcribe(self, audio: bytes, lang: str = "en") -> dict:
        model, kwargs = self.whisper, {}
        if lang == "sn":
            if not self.whisper_sn:
                raise RuntimeError("No Shona speech model is installed yet")
            model, kwargs = self.whisper_sn, {"language": "sn"}
        elif lang == "nd":
            fd, tmp = tempfile.mkstemp(suffix=".audio"); os.close(fd)
            try:
                from faster_whisper import decode_audio   # browser webm/ogg -> 16 kHz mono float32
                import numpy as np, struct as _st
                pcm = (np.clip(decode_audio(io.BytesIO(audio), sampling_rate=16000), -1, 1) * 32767).astype("<i2")
                with wave.open(tmp, "wb") as w:
                    w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes(pcm.tobytes())
                text = self.sidecar.call({"op": "asr_nd", "wav": tmp})["text"]
            finally:
                Path(tmp).unlink(missing_ok=True)
            return {"text": text, "language": "nd", "duration": 0}
        segments, info = model.transcribe(io.BytesIO(audio), beam_size=1, vad_filter=True, **kwargs)
        text = " ".join(s.text.strip() for s in segments).strip()
        return {"text": text, "language": info.language, "duration": round(info.duration, 2)}

    # ---- text-to-speech --------------------------------------------------------------------
    def synthesize(self, text: str, lang: str = "en") -> bytes:
        if lang in ("nd", "sn"):
            fd, tmp = tempfile.mkstemp(suffix=".wav"); os.close(fd)
            try:
                self.sidecar.call({"op": f"tts_{lang}", "text": text, "out": tmp})
                return Path(tmp).read_bytes()
            finally:
                Path(tmp).unlink(missing_ok=True)
        voice = self.voice
        if lang != "en":
            raise RuntimeError(f"No {config.LANGUAGES.get(lang, lang)} voice is installed yet")
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wav:
            voice.synthesize_wav(text, wav)
        return buf.getvalue()
