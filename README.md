# Shamwari

**An offline chat, voice and vision assistant that runs entirely on your own computer, in English, chiShona and isiNdebele.**

*Shamwari* is Shona for "friend". It chats by text or voice, understands images, and can act as an **agent**: it runs terminal commands, manages files and looks through your webcam, asking for your approval before anything risky. Nothing leaves your machine. It works on Windows, macOS and Linux with small models (the English setup is under 2 GB on disk).

## Features

- **Chat** with Qwen2.5-1.5B, streamed word by word.
- **Voice in and out**: tap the microphone and talk, and have replies read aloud.
- **Vision**: attach, paste or drop an image and ask about it (SmolVLM-500M).
- **Agent mode**: runs commands, reads and writes files, and looks through the webcam. Risky actions wait for an Allow / Deny click.
- **Three languages**: English, chiShona and isiNdebele, each with speech-to-text, voice and chat (see [Languages](#languages)).
- **Private**: no accounts, no cloud calls while it runs. The internet is only needed once, to download the models.
- **One command to install**: `python setup.py` sets up the environment, the right llama.cpp for your machine and every model, and can re-check it all at any time.

## Quick start

```bash
git clone git@github.com:astra-vlabs/tinychat.git
cd tinychat
python setup.py        # first time only: installs and verifies everything (use python3 on macOS/Linux)
```

Then start it:

| OS | Command |
|---|---|
| Windows | `start.bat` |
| macOS / Linux | `./start.sh` |

Open <http://127.0.0.1:8000>. The first start takes 10 to 30 seconds while the models load.

## Requirements

| | Minimum | Notes |
|---|---|---|
| **OS** | Windows 10/11, macOS, or Linux (an Ubuntu-style glibc distribution) | 64-bit. Setup picks a matching llama.cpp for Windows x64/arm64, macOS Apple Silicon/Intel and Linux x64/arm64. Tested on Windows 11; the macOS and Linux paths are covered by unit tests of the download selection but have not been run on real machines. |
| **Python** | 3.10 or newer | The speech helper (Shona and Ndebele) needs 3.10 to 3.13. Setup finds one if your default is newer. |
| **Disk** | 3 GB for English | Roughly 12 GB more for chiShona and isiNdebele (models plus PyTorch). This is an estimate from the model file sizes, not a measured clean install. |
| **RAM** | 8 GB for English | Roughly 4 GB more while Shona or Ndebele is in use (an estimate; the Ndebele recognizer and the translator are the two large ones). |
| **GPU** | Optional | Any Vulkan GPU (NVIDIA, AMD, Intel) or Apple Silicon makes replies much faster. Without one it uses the CPU. |
| **Webcam, microphone** | Optional | Used through the browser, which asks permission. |

The speech helper needs PyTorch, which has no 2.8 wheels for Intel Macs or Windows on ARM. On those machines setup skips it and English works as normal.

## Installation

```bash
python setup.py            # install what is missing; asks before the large optional download
python setup.py --check    # verify only: changes and downloads nothing, exit code 1 if something is missing
python setup.py --yes      # no questions: install everything, including Shona and Ndebele
python setup.py --english-only
python setup.py --llama-build cpu    # force a llama.cpp build: auto (default), cpu, vulkan or cuda
```

Setup is safe to run again at any time: each step first checks whether it is already done. If a download is interrupted, run it again to resume. It does six things:

1. **Python**: checks the version.
2. **`.venv`**: creates the app's virtual environment and installs `requirements.txt`.
3. **llama.cpp**: downloads the right prebuilt `llama-server` (release `b11966`) into `bin/llama.cpp`.
   Windows gets the Vulkan build, macOS gets the Metal build, Linux gets the Vulkan build if the Vulkan loader is installed and the CPU build otherwise.
4. **Models**: Qwen2.5-1.5B, SmolVLM-500M, Whisper base and a Piper voice into `models/` (about 1.9 GB).
5. **Speech helper** (optional, about 8 GB): a second environment, `.venv-speech`, with PyTorch. It caches the Shona and Ndebele models in `models/hf`, converts the Shona Whisper model into `models/stt/faster-whisper-small-shona`, then loads every model once to prove it works.
6. **Verification**: imports the server, runs `llama-server`, and lists the GPUs llama.cpp can use.

**Platform notes**

- *Windows*: nothing extra is needed. Git for Windows is optional and lets the agent use Git Bash.
- *macOS*: nothing extra is needed. If Gatekeeper blocks `llama-server`, setup has already cleared the quarantine flag; if it still complains, run `xattr -dr com.apple.quarantine bin/llama.cpp`.
- *Linux*: needs `python3-venv` (`sudo apt install python3-venv`). For GPU speed install the Vulkan loader (`sudo apt install libvulkan1`) and your GPU's Vulkan driver, then run `python3 setup.py --llama-build vulkan`. If `llama-server` reports missing libraries, install `libgomp1`.

**Manual install**, if you prefer to do each step yourself:

```bash
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt        # Windows: .venv\Scripts\python
.venv/bin/python scripts/download_models.py
# download a llama.cpp release for your OS from https://github.com/ggml-org/llama.cpp/releases
# and unpack it so that bin/llama.cpp/llama-server exists (llama-server.exe on Windows)
```

## Using Shamwari

You can type, tap the microphone and talk (Esc cancels), or attach an image by picking, pasting or dropping it. Replies are read aloud while **Voice replies** is on. The **On-device** pill shows which models are loaded. With **Agent** on (the default) Shamwari can use its tools; turn it off for plain chat. The language chip next to them switches between English, chiShona and isiNdebele.

## Languages

English works out of the box. chiShona and isiNdebele switch on when the speech helper is installed.

| | chiShona | isiNdebele |
|---|---|---|
| **Speech-to-text** | [steja/whisper-small-shona](https://huggingface.co/steja/whisper-small-shona), converted for faster-whisper (runs in the app) | [fastinom/Ndebele_ASR](https://huggingface.co/fastinom/Ndebele_ASR) encoder with the Zulu adapter from [facebook/mms-1b-all](https://huggingface.co/facebook/mms-1b-all) (helper process) |
| **Voice** | [facebook/mms-tts-sna](https://huggingface.co/facebook/mms-tts-sna) (helper process) | [multilingual-tts/VITS-OpenBible-Ndebele](https://huggingface.co/multilingual-tts/VITS-OpenBible-Ndebele) (helper process) |
| **Chat** | your question is translated to English, answered by the normal model, and the answer is translated back, sentence by sentence, with [NLLB-200 600M](https://huggingface.co/facebook/nllb-200-distilled-600M) (Shona code `sna_Latn`) | the same, using Zulu (`zul_Latn`) as the closest language NLLB supports |

**How it was tested.** Shona speech-to-text transcribed three real recordings from Google's FLEURS set essentially word for word (the app lowercases and drops punctuation). Ndebele speech-to-text scored an 18% word error rate and a 3% character error rate on five 20-second Zimbabwean Ndebele clips from the AfriVoice dataset, with almost all errors being one or two letters in a word. Both voices were round-tripped through speech-to-text and came back readable. These are small samples, not a benchmark.

**Things to know**

- The listed Ndebele recognizer on its own returned garbage on real speech, so its encoder is paired with the official Zulu adapter, which works well on Zimbabwean Ndebele. A 1B Shona/Ndebele chat model was also tried and only echoed questions back, so chat goes through translation and the English model instead.
- Because the answer comes from the English model, it can be wrong or invented just as in English, and the translation can lose nuance. Ndebele goes through Zulu, so some phrasing may read as Zulu.
- The agent (tools, webcam, commands) is English only. Shona and Ndebele are plain chat.
- Replies are capped at about three short sentences so they stay fast. On the development laptop (RTX 3060) a reply starts in 4 to 8 seconds. Translations are cached, so long chats do not slow down.
- The helper loads its models the first time each is used and runs as a separate process, so English-only use never touches it.
- The speech models are licensed **non-commercial** (see [Models and licenses](#models-and-licenses)).

## How it fits together

```
browser (static/index.html)
  |- microphone ----> POST /api/stt  -> Whisper base (English) | Shona Whisper | helper: MMS + Zulu adapter (Ndebele)
  |- image + question -> POST /api/chat -> SmolVLM-500M describes it, Qwen2.5-1.5B answers
  |- text (English) --> POST /api/chat -> Qwen2.5-1.5B (or the agent loop with tools) -> streamed reply
  |- text (Shona/Ndebele) -> POST /api/chat -> helper: NLLB to English -> Qwen2.5-1.5B -> NLLB back, per sentence
  '- Listen -----------> POST /api/tts  -> Piper (English) | helper: MMS-TTS (Shona), VITS (Ndebele) -> WAV
```

Two `llama-server` processes (text on :8081, vision on :8082) run the GGUF models. The speech helper (`app/sidecar_worker.py`) is started on demand in `.venv-speech` and talks to the app over stdin/stdout, so the app's own environment never needs PyTorch.

## Agent

Shamwari plans, calls a tool, reads the result and continues until the task is done (up to 10 steps), all inside the normal chat. Each step appears in the reply as a card. Commands stream their output into a terminal block. **Stop** cancels the task and kills any running command.

| Tool | What it does | Asks first? |
|---|---|---|
| `run_command` | Runs a command in the workspace (Git Bash if installed on Windows, else PowerShell; bash on macOS and Linux); 2-minute timeout | Only if it is not read-only |
| `list_directory`, `read_file` | Inspect folders and text files | Only for secrets (`.env`, SSH keys, credentials) |
| `write_file` | Create a file | When it overwrites a file or writes outside the workspace |
| `delete_file` | Delete a file or folder | Always. Drive roots, your home folder and system folders are blocked |
| `look_at_webcam` | Take a photo and describe it with SmolVLM | No (the browser asks for camera permission once) |

**Approvals.** A command runs without asking only if every part of it is a known read-only program (`ls`, `cat`, `grep`, `git status`, `python --version`, ...) with no redirection, command substitution, network access or secret paths. Everything else (deleting, moving, installing, running scripts, `curl`, `git push`, `kill`, ...) shows an **Allow / Deny** card with the reason. A few system-wiping commands (`rm -rf /`, `format C:`, `diskpart`, ...) are always blocked. Settings has *Ask before every command*. The rules live in `app/tools.py` and are covered by `tests/test_policy.py`.

**Self-check.** A 1.5B model sometimes claims work it skipped, stops halfway, or invents results. Before accepting an answer the agent checks it (`self_check` in `app/agent.py`): files it claims to have created must exist and the actions you asked for must have been attempted. A failed check withdraws the answer and the model continues, up to twice per turn, after which a **Not done:** line is added so a false claim never stands. Other safeguards: a declined action is never reported as done, unambiguous requests ("what's on my webcam?", "delete notes.txt") are acted on directly, tools are only offered when relevant, repeated identical calls are skipped, and a tool call written out as text is recovered and still goes through approval.

It is still a 1.5B model, so expect the occasional miss on open-ended multi-step tasks. When that happens the answer says what was not done instead of claiming success.

**Workspace.** Commands run in `workspace/` by default; change it in Settings to point Shamwari at a project.

## Webcam

The browser owns the webcam, so Shamwari uses the one on the device you are chatting from. When the agent wants to look, the page turns the camera on, takes a JPEG, turns it off again and posts the photo to the server, where SmolVLM describes it. The first time, the browser asks for permission. Browsers allow cameras only on `https` or `localhost`, so with `SHAMWARI_HOST=0.0.0.0` other devices can chat but cannot use their webcam. Ask things like *"What can you see?"* or *"How many fingers am I holding up?"*.

## Configuration

Everything is in `app/config.py` and can be overridden with environment variables:

| Variable | Meaning |
|---|---|
| `SHAMWARI_HOST`, `SHAMWARI_PORT` | Where the web UI listens (default `127.0.0.1:8000`) |
| `SHAMWARI_DEVICE` | llama.cpp device (for example `Vulkan1`, or `none` for CPU; `python setup.py --check` lists the names). Default auto-picks a discrete GPU over an integrated one |
| `SHAMWARI_LLAMA_SERVER` | Path to a `llama-server` you built or installed yourself |
| `SHAMWARI_LLM`, `SHAMWARI_VLM`, `SHAMWARI_VLM_MMPROJ`, `SHAMWARI_STT`, `SHAMWARI_TTS` | Swap in other model files |
| `SHAMWARI_STT_DEVICE=cuda` | Run Whisper on an NVIDIA GPU (needs cuBLAS and cuDNN 9) |
| `SHAMWARI_STT_SN` | Path to the converted Shona Whisper model |
| `SHAMWARI_SIDECAR_PYTHON`, `SHAMWARI_SIDECAR_HF_HOME` | Python of the speech venv, and the Hugging Face cache it loads from |
| `SHAMWARI_WORKSPACE`, `SHAMWARI_DATA` | Default agent workspace, and where `settings.json` lives |
| `SHAMWARI_AGENT_MAX_STEPS` (10), `SHAMWARI_COMMAND_TIMEOUT` (120 s), `SHAMWARI_SHELL` | Agent limits and shell (`powershell`, or a path to a bash) |
| `SHAMWARI_SYSTEM_PROMPT`, `SHAMWARI_OPEN_BROWSER=1` | Change the personality; open the chat when ready |

Logs from the two llama.cpp servers go to `logs/llm.log` and `logs/vlm.log`.

Swapping models: any chat GGUF of 2 GB or less works for text (Llama-3.2-1B, gemma-3-1b, Qwen3-1.7B); `faster-whisper-tiny` or `-small` for speech-to-text; any voice from [rhasspy/piper-voices](https://huggingface.co/rhasspy/piper-voices).

## Folder structure

```
tinychat/
  setup.py                first-time setup and health check (Windows, macOS, Linux)
  start.bat / start.sh    launchers
  requirements.txt        app packages (FastAPI, faster-whisper, Piper, ...)
  requirements-speech.txt speech helper packages (PyTorch, transformers, coqui-tts)
  app/
    server.py             FastAPI routes: chat, stt, tts, vision, agent, settings
    models.py             llama.cpp servers, Whisper, Piper, speech helper client, translation chat
    sidecar_worker.py     the speech helper process (run by .venv-speech; `--warm` loads every model)
    agent.py, tools.py    the agent loop, approvals and tool implementations
    config.py, settings.py
    static/index.html     the whole web UI
  scripts/
    download_models.py    downloads the English models
    build_dist.py         builds the portable Windows package
    smoke_test.py         end-to-end check against a running server
  tests/                  unit tests and the agent end-to-end test
  packaging/              files for the portable Windows package
  models/  bin/  logs/  data/  workspace/   created locally by setup and at run time (not in git)
  .venv/  .venv-speech/                     virtual environments (not in git)
```

## Tests

```bash
python -m tests.test_policy        # approval rules for commands and files
python -m tests.test_self_check    # the agent's answer checks
python -m tests.test_webcam        # webcam detection and photo validation
python -m tests.test_shell         # the command runner
python -m tests.test_setup         # setup.py platform logic (add --online to confirm every download URL exists)
```

Use the virtual environment's Python (`.venv/bin/python`, or `.venv\Scripts\python` on Windows). With the server running, `scripts/smoke_test.py <photo.jpg>` checks text generation, a speech round trip and image recognition, and `python -m tests.agent_e2e` drives real agent turns. Both need a photo to play the webcam's part; put any `.jpg` at `tests/assets/cats.jpg`. The end-to-end test writes to the server's workspace, so point it at a test instance with `SHAMWARI_DATA` and `SHAMWARI_WORKSPACE`.

## API

| Endpoint | Input | Output |
|---|---|---|
| `POST /api/chat` | `{"messages": [...], "image": "data:image/...;base64,..."?, "agent": true?, "lang": "en"\|"sn"\|"nd"?}` | NDJSON stream: `vision`, `delta`, `error`, `done`, plus agent events (`tool_start`, `approval`, `webcam_request`, ...) |
| `POST /api/stt` | multipart `file` (webm/wav/mp3/...), `lang` | `{"text", "language", "duration"}` |
| `POST /api/tts` | `{"text", "lang"?}` | `audio/wav` |
| `POST /api/vision` | multipart `file`, `?question=` | `{"description"}` |
| `POST /api/agent/approve` | `{"approval_id", "approved"}` | answers a pending approval |
| `POST /api/agent/frame` | `{"request_id", "image"?, "error"?}` | answers a `webcam_request` |
| `GET /api/settings`, `PUT /api/settings/agent` | `{"workspace"?, "ask_every_command"?}` | agent settings |
| `GET /api/health` | | loaded models, GPU device and which parts each language has |

## Portable Windows package

```bat
.venv\Scripts\python scripts\build_dist.py
```

builds `dist/`, a self-contained copy that runs on another Windows 10/11 PC with nothing installed: the launcher, an embedded Python with the app's packages, the app compiled to bytecode, `llama-server.exe` and the English models. It does not include the Shona and Ndebele speech helper. Copy the `dist` folder to the other PC and run `start.bat`.

## Troubleshooting

- **`start.bat` or `start.sh` closes at once or says the port is in use**: another Shamwari is already running. Close it, or set `SHAMWARI_PORT` to another port.
- **Slow replies**: run `python setup.py --check` and look at the line listing the devices llama.cpp can use. With none listed it is running on the CPU. Install your GPU's Vulkan driver (Linux) or update your graphics driver.
- **Shona or Ndebele says it needs the speech helper**: run `python setup.py` and answer yes to the speech step.
- **Out of memory with Shona or Ndebele**: close other programs, or use English only (`python setup.py --english-only`).
- **A download stopped half way**: run `python setup.py` again; it resumes.

## Models and licenses

The code in this repository is released under the [MIT License](LICENSE). The models are separate downloads under their own licenses. Check them before using Shamwari commercially.

| Model | License |
|---|---|
| [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF) | Apache-2.0 |
| [SmolVLM-500M-Instruct](https://huggingface.co/ggml-org/SmolVLM-500M-Instruct-GGUF) | Apache-2.0 |
| [faster-whisper-base](https://huggingface.co/Systran/faster-whisper-base) | MIT |
| [Piper voices](https://huggingface.co/rhasspy/piper-voices) | MIT (per voice, see its model card) |
| [whisper-small-shona](https://huggingface.co/steja/whisper-small-shona) | Apache-2.0 |
| [VITS-OpenBible-Ndebele](https://huggingface.co/multilingual-tts/VITS-OpenBible-Ndebele) | CC-BY-SA-4.0 |
| [NLLB-200 distilled 600M](https://huggingface.co/facebook/nllb-200-distilled-600M) | **CC-BY-NC-4.0 (non-commercial)** |
| [MMS-TTS Shona](https://huggingface.co/facebook/mms-tts-sna) | **CC-BY-NC-4.0 (non-commercial)** |
| [MMS-1B-all](https://huggingface.co/facebook/mms-1b-all) (Zulu adapter) | **CC-BY-NC-4.0 (non-commercial)** |
| [fastinom/Ndebele_ASR](https://huggingface.co/fastinom/Ndebele_ASR) | no license declared; derived from MMS-1B-all, so treat it as non-commercial |

The translation, Shona voice and Ndebele speech-to-text models are non-commercial, so the Shona and Ndebele features are for non-commercial use unless you replace those models. English-only use (`--english-only`) involves none of them. llama.cpp is MIT licensed.
