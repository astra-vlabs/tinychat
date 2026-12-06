"""Shamwari web server: chat UI + /api endpoints for chat (with an optional tool-using agent),
vision, speech-to-text, text-to-speech, the webcam and settings.

Run:  .venv\\Scripts\\python -m app.server
"""
import base64
import json
import re
import socket
import threading
import webbrowser
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from . import config, tools
from .agent import Agent, Pending
from .models import Models
from .settings import Settings

models = Models()
settings = Settings()
approvals = Pending()
frames = Pending()  # webcam photos the agent asked the browser for
agent = Agent(models, settings, approvals, frames)
tts_lock = threading.Lock()
STATIC = Path(__file__).parent / "static"


@asynccontextmanager
async def lifespan(_app):
    settings.create_if_missing()
    config.WORKSPACE.mkdir(parents=True, exist_ok=True)
    await run_in_threadpool(tools.command_path)  # checks for Python once, before the agent runs anything
    await run_in_threadpool(models.load)
    await agent.warmup()
    url = f"http://{'127.0.0.1' if config.HOST in ('0.0.0.0', '::') else config.HOST}:{config.PORT}"
    print(f"[shamwari] ready: open {url}", flush=True)
    if config.OPEN_BROWSER:
        threading.Timer(1.0, webbrowser.open, [url]).start()  # after uvicorn starts listening
    yield
    models.close()


app = FastAPI(title="Shamwari", lifespan=lifespan)


class ChatRequest(BaseModel):
    messages: list[dict]
    image: str | None = None  # data URL, attached to the last user message
    agent: bool = False       # let the model use tools (terminal, files, webcam)
    lang: str = "en"          # "en", "sn" (Shona) or "nd" (Ndebele); the latter two chat without tools


class ApprovalRequest(BaseModel):
    approval_id: str
    approved: bool


class FrameRequest(BaseModel):
    request_id: str
    image: str | None = None   # data URL of the webcam photo
    width: int | None = None
    height: int | None = None
    label: str | None = None   # the webcam's name, e.g. "Integrated Camera"
    error: str | None = None   # why there's no photo (permission blocked, no webcam, ...)


class AgentSettingsRequest(BaseModel):
    workspace: str | None = None
    ask_every_command: bool | None = None


class TTSRequest(BaseModel):
    text: str
    lang: str = "en"


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


def _size_mb(*paths: Path) -> int:
    files = [f for p in paths for f in ([p] if p.is_file() else p.rglob("*")) if f.is_file() and ".cache" not in f.parts]
    return round(sum(f.stat().st_size for f in files) / 1e6)


@app.get("/api/health")
def health():
    files = {
        "text": (config.LLM_MODEL,),
        "vision": (config.VLM_MODEL, config.VLM_MMPROJ),
        "stt": (config.STT_MODEL,),
        "tts": (config.TTS_VOICE,),
    }
    return {
        "device": models.device,
        "languages": {code: {"name": config.LANGUAGES[code], **parts} for code, parts in models.languages().items()},
        "models": {
            role: {"label": config.MODEL_LABELS[role], "file": paths[0].name, "size_mb": _size_mb(*paths)}
            for role, paths in files.items()
        },
    }


def clean_history(raw: list[dict], with_tools: bool, budget: int = 24_000) -> list[dict]:
    """Validate the client's history and keep the most recent part that fits the model's context."""
    messages = []
    for m in raw:
        role, content = m.get("role"), m.get("content")
        if role == "user" and isinstance(content, str):
            messages.append({"role": "user", "content": content})
        elif role == "assistant" and isinstance(m.get("tool_calls"), list) and m["tool_calls"]:
            if with_tools:
                messages.append({"role": "assistant", "content": content or "", "tool_calls": m["tool_calls"]})
        elif role == "assistant" and isinstance(content, str):
            messages.append({"role": "assistant", "content": content})
        elif role == "tool" and with_tools and isinstance(content, str) and m.get("tool_call_id"):
            messages.append({"role": "tool", "tool_call_id": m["tool_call_id"], "content": content})
    # Keep tool details only for the previous turn (for follow-ups like "what did it print?"); older turns keep
    # just their final answers. Long tool transcripts make a small model lose track of the current request.
    users = [i for i, m in enumerate(messages) if m["role"] == "user"]
    cutoff = users[-2] if len(users) >= 2 else 0
    messages = [m for i, m in enumerate(messages)
                if i >= cutoff or m["role"] == "user" or (m["role"] == "assistant" and not m.get("tool_calls"))]
    kept, total = [], 0
    for m in reversed(messages):
        size = len(m.get("content") or "") + len(json.dumps(m.get("tool_calls", "")))
        if kept and total + size > budget:
            break
        kept.append(m)
        total += size
    kept.reverse()
    while kept and kept[0]["role"] != "user":  # never start mid tool-exchange
        kept.pop(0)
    return kept


@app.post("/api/chat")
async def chat(req: ChatRequest):
    """Streams NDJSON events: vision, delta, error, done, plus the agent events listed in app/agent.py."""
    messages = clean_history(req.messages, with_tools=req.agent)
    if not messages or messages[-1]["role"] != "user":
        raise HTTPException(400, "last message must be from the user")

    async def events():
        try:
            if req.image:
                question = messages[-1]["content"]
                description = await models.describe_image(req.image, question)
                # The text model can't see pixels, so the vision model's description rides along in the prompt.
                messages[-1] = {"role": "user", "content": f"{question}\n\n[Attached image - vision model description: {description}]"}
                yield json.dumps({"type": "vision", "text": description, "user_content": messages[-1]["content"]}) + "\n"
            if req.lang != "en":
                # Shona/Ndebele: translate to English, answer with the normal model, translate back
                # (no tools: the agent is English-only). Needs the speech helper that setup.py installs.
                if req.lang not in config.LANGUAGES:
                    raise ValueError(f"unknown language {req.lang!r}")
                if not models.sidecar.available:
                    raise RuntimeError(f"{config.LANGUAGES[req.lang]} needs the speech helper: run `python setup.py`")
                async for delta in models.chat_translated(messages, req.lang):
                    yield json.dumps({"type": "delta", "text": delta}) + chr(10)
            elif req.agent:
                async for ev in agent.run(messages):
                    yield json.dumps(ev) + "\n"
            else:
                async for delta in models.chat_stream([{"role": "system", "content": config.SYSTEM_PROMPT}, *messages]):
                    yield json.dumps({"type": "delta", "text": delta}) + "\n"
        except Exception as e:  # surface model errors in the chat instead of a dropped stream
            yield json.dumps({"type": "error", "text": f"{type(e).__name__}: {e}"}) + "\n"
        yield json.dumps({"type": "done"}) + "\n"

    return StreamingResponse(events(), media_type="application/x-ndjson")


@app.post("/api/vision")
async def vision(file: UploadFile = File(...), question: str = ""):
    data_url = f"data:{file.content_type or 'image/jpeg'};base64,{base64.b64encode(await file.read()).decode()}"
    return {"description": await models.describe_image(data_url, question)}


@app.post("/api/stt")
async def stt(file: UploadFile = File(...), lang: str = Form("en")):
    audio = await file.read()
    if not audio:
        raise HTTPException(400, "empty audio")
    try:
        return await run_in_threadpool(models.transcribe, audio, lang)
    except RuntimeError as e:
        raise HTTPException(501, str(e))


def speakable(text: str) -> str:
    """Strip markdown so the voice doesn't read out asterisks and code fences."""
    text = re.sub(r"```.*?```", " (code omitted) ", text, flags=re.S)
    text = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"[*_`#>|]+", "", text)
    return re.sub(r"\s+", " ", text).strip()


@app.post("/api/tts")
async def tts(req: TTSRequest):
    text = speakable(req.text)
    if not text:
        raise HTTPException(400, "nothing to say")

    def run():
        with tts_lock:
            return models.synthesize(text, req.lang)

    try:
        return Response(await run_in_threadpool(run), media_type="audio/wav")
    except RuntimeError as e:
        raise HTTPException(501, str(e))


# ---- agent ---------------------------------------------------------------------------------------

@app.post("/api/agent/approve")
def approve(req: ApprovalRequest):
    if not approvals.resolve(req.approval_id, req.approved):
        raise HTTPException(404, "That request has already been answered or has expired")
    return {"ok": True}


@app.post("/api/agent/frame")
def webcam_frame(req: FrameRequest):
    if not frames.resolve(req.request_id, req.model_dump()):
        raise HTTPException(404, "That request has already been answered or has expired")
    return {"ok": True}


# ---- settings ------------------------------------------------------------------------------------

def settings_payload():
    return {"agent": {**settings.agent, "shell": tools.SHELL_NAME}}


@app.get("/api/settings")
def get_settings():
    return settings_payload()


@app.put("/api/settings/agent")
def put_agent_settings(req: AgentSettingsRequest):
    try:
        settings.update_agent(req.workspace, req.ask_every_command)
    except (ValueError, OSError) as e:
        raise HTTPException(400, str(e))
    return settings_payload()


def port_in_use(host: str, port: int) -> bool:
    with socket.socket() as s:
        try:
            s.bind((host, port))
        except OSError:
            return True
    return False


if __name__ == "__main__":
    if port_in_use(config.HOST, config.PORT):  # say so now, not after loading every model
        raise SystemExit(f"[shamwari] Port {config.PORT} is already in use, probably by another Shamwari window. "
                         f"Close it, or set SHAMWARI_PORT to another port.")
    uvicorn.run(app, host=config.HOST, port=config.PORT)
