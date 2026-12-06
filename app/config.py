"""Paths, ports and model choices. Override any of them with environment variables."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
LOGS = ROOT / "logs"
DATA = Path(os.getenv("SHAMWARI_DATA", ROOT / "data"))  # settings.json: agent options

IS_WINDOWS = os.name == "nt"
LLAMA_SERVER = Path(os.getenv("SHAMWARI_LLAMA_SERVER", ROOT / "bin" / "llama.cpp" / ("llama-server.exe" if IS_WINDOWS else "llama-server")))
# llama.cpp device name (e.g. "Vulkan1"), "none" for CPU only, or empty to auto-pick the discrete GPU.
LLAMA_DEVICE = os.getenv("SHAMWARI_DEVICE", "")

# Text generation: Qwen2.5-1.5B-Instruct, 4-bit (~1.1 GB)
LLM_MODEL = Path(os.getenv("SHAMWARI_LLM", MODELS / "llm" / "qwen2.5-1.5b-instruct-q4_k_m.gguf"))
LLM_PORT = int(os.getenv("SHAMWARI_LLM_PORT", 8081))
LLM_CTX = int(os.getenv("SHAMWARI_LLM_CTX", 8192))

# Image understanding / object recognition: SmolVLM-500M-Instruct (~0.55 GB incl. vision projector)
VLM_MODEL = Path(os.getenv("SHAMWARI_VLM", MODELS / "vision" / "SmolVLM-500M-Instruct-Q8_0.gguf"))
VLM_MMPROJ = Path(os.getenv("SHAMWARI_VLM_MMPROJ", MODELS / "vision" / "mmproj-SmolVLM-500M-Instruct-Q8_0.gguf"))
VLM_PORT = int(os.getenv("SHAMWARI_VLM_PORT", 8082))

# Speech-to-text: Whisper base via faster-whisper (~145 MB). CPU int8 needs no CUDA libraries.
STT_MODEL = Path(os.getenv("SHAMWARI_STT", MODELS / "stt" / "faster-whisper-base"))
STT_DEVICE = os.getenv("SHAMWARI_STT_DEVICE", "cpu")
STT_COMPUTE = os.getenv("SHAMWARI_STT_COMPUTE", "int8")

# Text-to-speech: Piper en_US-lessac-medium (~63 MB)
TTS_VOICE = Path(os.getenv("SHAMWARI_TTS", MODELS / "tts" / "en" / "en_US" / "lessac" / "medium" / "en_US-lessac-medium.onnx"))

HOST = os.getenv("SHAMWARI_HOST", "127.0.0.1")
PORT = int(os.getenv("SHAMWARI_PORT", 8000))
OPEN_BROWSER = os.getenv("SHAMWARI_OPEN_BROWSER", "0") == "1"  # open the chat in the browser once models are ready

# Agent: where commands run by default (changeable in Settings), and its limits.
WORKSPACE = Path(os.getenv("SHAMWARI_WORKSPACE", ROOT / "workspace"))
SHELL = os.getenv("SHAMWARI_SHELL", "")  # empty: Git Bash if installed, else PowerShell; or "powershell", or a bash.exe path
AGENT_MAX_STEPS = int(os.getenv("SHAMWARI_AGENT_MAX_STEPS", 10))
COMMAND_TIMEOUT = int(os.getenv("SHAMWARI_COMMAND_TIMEOUT", 120))  # seconds per command
APPROVAL_TIMEOUT = 600  # seconds to wait for the user to allow/deny an action
WEBCAM_TIMEOUT = 60     # seconds to wait for the browser's webcam photo (the first time it asks for permission)
# Extra chat-template variables for the LLM (e.g. turns off Qwen3's thinking mode; ignored by other models).
LLM_TEMPLATE_KWARGS = {"enable_thinking": False}

SYSTEM_PROMPT = os.getenv(
    "SHAMWARI_SYSTEM_PROMPT",
    "You are Shamwari (Shona for 'friend'), a warm, helpful assistant running fully offline on "
    "small local models. Keep answers concise and conversational. When the user shares an image "
    "you receive a description of it from a vision model; use it to answer questions about the image.",
)

# Display names shown in the UI, keyed by role.
MODEL_LABELS = {
    "text": os.getenv("SHAMWARI_LLM_LABEL", "Qwen2.5 1.5B"),
    "vision": os.getenv("SHAMWARI_VLM_LABEL", "SmolVLM 500M"),
    "stt": os.getenv("SHAMWARI_STT_LABEL", "Whisper base"),
    "tts": os.getenv("SHAMWARI_TTS_LABEL", "Piper Lessac"),
}


# ---- Languages --------------------------------------------------------------------------------------
# English works out of the box. chiShona ("sn") and isiNdebele ("nd") switch on per part when `python setup.py`
# has installed the speech helper (a second venv with PyTorch, see requirements-speech.txt):
#   Shona speech-to-text   models/stt/faster-whisper-small-shona   (steja/whisper-small-shona, converted by setup.py)
#   Shona voice            facebook/mms-tts-sna                    (helper process)
#   Ndebele speech-to-text fastinom/Ndebele_ASR encoder + Zulu adapter from facebook/mms-1b-all (helper process)
#   Ndebele voice          multilingual-tts/VITS-OpenBible-Ndebele (helper process)
#   chat                   the English model, with facebook/nllb-200-distilled-600M translating both ways
LANGUAGES = {"en": "English", "sn": "chiShona", "nd": "isiNdebele"}
STT_MODEL_SN = Path(os.getenv("SHAMWARI_STT_SN", MODELS / "stt" / "faster-whisper-small-shona"))


def _first_existing(*paths: Path) -> Path:
    """The first path that exists, else the first one (where setup.py will create it)."""
    return next((p for p in paths if p.exists()), paths[0])


_VENV_PY = ("Scripts", "python.exe") if IS_WINDOWS else ("bin", "python")
# Python of the speech helper's venv (torch + coqui-tts + transformers). `_work/sidecar` is the old dev location.
SIDECAR_PYTHON = Path(os.getenv("SHAMWARI_SIDECAR_PYTHON", _first_existing(
    ROOT / ".venv-speech" / Path(*_VENV_PY), ROOT / "_work" / "sidecar" / Path(*_VENV_PY))))
# Hugging Face cache the helper loads its models from (filled by setup.py). `_work/cache` is the old dev location.
SIDECAR_HF_HOME = Path(os.getenv("SHAMWARI_SIDECAR_HF_HOME", _first_existing(MODELS / "hf", ROOT / "_work" / "cache")))
