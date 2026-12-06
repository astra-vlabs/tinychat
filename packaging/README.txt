SHAMWARI - offline chat and agent on small local models
=======================================================

Shamwari chats by text or voice, understands images, and can act as an agent: it runs commands, manages
files and looks through your webcam, asking before anything risky. Everything runs on this PC; it needs
no internet connection.

Requirements
------------
- Windows 10 or 11, 64-bit
- About 3 GB of free disk space and 8 GB of RAM
- A webcam (optional), for "what can you see?" questions
- A graphics card is optional. With a Vulkan-capable GPU (most NVIDIA, AMD and Intel GPUs with current drivers)
  replies are fast; without one Shamwari uses the CPU, which is slower but works.
Nothing else needs to be installed: Python and everything else it needs are in this folder.

Start
-----
1. Copy the whole folder anywhere (for example C:\Shamwari). Keep the folders together.
2. Double-click start.bat. The first start takes up to a minute while the models load; your browser opens
   http://127.0.0.1:8000 when Shamwari is ready.
3. Keep the start.bat window open while you use Shamwari. Close it to stop Shamwari.

If Windows SmartScreen warns about start.bat (it can when the folder came from a download), choose
"More info" > "Run anyway".

Using it
--------
- Type, or tap the microphone and talk. Attach an image by picking, pasting or dropping it.
- Voice replies (switch below the message box) reads answers aloud.
- Agent (switch below the message box) lets Shamwari use tools: run commands, read and write files, and look
  through your webcam. Each step shows as a card. Anything that deletes, overwrites, installs, runs a program or
  uses the network waits for you to press Allow or Deny. The Stop button cancels a task.
- Webcam: ask "What can you see?", "What am I holding?" or "Is anyone behind me?". Shamwari takes a photo, shows
  it in the chat and describes it. The first time, your browser asks whether Shamwari may use the camera:
  choose Allow. The webcam is on only while the photo is taken. The Webcam button (top right) shows its status,
  lets you choose a camera if you have more than one, and has a live preview.
- Agent commands run in the workspace folder (changeable in Settings). Git Bash is used if Git for Windows is
  installed, otherwise PowerShell. If Python isn't installed, the agent uses the bundled Python to run the
  scripts it writes.

Folders
-------
start.bat      the launcher
shamwari.cfg   settings: port, GPU, browser, agent limits (open in Notepad; instructions inside)
data\          your settings (agent options) in settings.json, created on the first start.
               Keep this folder when you install a newer version.
workspace\     default folder for the agent's commands and files
logs\          logs from the model servers, useful when something goes wrong
app\           Shamwari itself (compiled)
runtime\       bundled Python 3.13 and libraries
bin\           llama.cpp model server
models\        the four models: Qwen2.5-1.5B-Instruct (text), SmolVLM-500M (vision), Whisper base (speech to
               text), Piper Lessac (text to speech)

Troubleshooting
---------------
- "Port 8000 is already in use" or the window closes with an error: set SHAMWARI_PORT=8001 (or another free
  port) in shamwari.cfg and start again.
- Replies are very slow: the GPU may not be in use. Check logs\llm.log, and update your graphics driver.
  SHAMWARI_DEVICE=none in shamwari.cfg forces the CPU if the GPU causes problems.
- "Webcam access is blocked": click the camera icon in the browser's address bar, allow the camera for
  this page, and ask again. "The webcam is in use by another app": close Zoom, Teams, the Camera app and so on.

Third-party software and models keep their own licenses: Python (runtime\LICENSE.txt), llama.cpp
(bin\llama.cpp\LICENSE*), the Python libraries in runtime\Lib\site-packages (each *.dist-info folder), and the
models (see their pages on huggingface.co: Qwen/Qwen2.5-1.5B-Instruct-GGUF, ggml-org/SmolVLM-500M-Instruct-GGUF,
Systran/faster-whisper-base, rhasspy/piper-voices).
