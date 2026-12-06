#!/usr/bin/env python3
"""Shamwari first-time setup and health check. Works on Windows, macOS and Linux, standard library only.

    python setup.py                 install whatever is missing (asks before the big optional download)
    python setup.py --check         only verify; change nothing, download nothing (exit code 1 if something is missing)
    python setup.py --yes           no questions: install everything, including chiShona + isiNdebele support
    python setup.py --english-only  skip the speech helper (about 8 GB and 5 GB of RAM less)

Safe to run again at any time: every step first checks whether it is already done and skips if so.

What it sets up
  1. Python           3.10 or newer (this script runs on whatever python you start it with)
  2. .venv            the app's virtual environment + requirements.txt
  3. llama.cpp        the right prebuilt llama-server for this OS, CPU and GPU, in bin/llama.cpp
  4. models/          Qwen2.5 1.5B (chat), SmolVLM 500M (vision), Whisper base (speech-to-text), Piper (voice)
  5. speech helper    optional: .venv-speech with PyTorch, the Shona and Ndebele models in models/hf, and the
                      Shona Whisper model converted to models/stt/faster-whisper-small-shona
  6. verification     starts each part once to prove it loads (llama-server, the Python packages, the speech models)
"""
from __future__ import annotations

import argparse
import ctypes.util
import glob
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from app import config  # noqa: E402  (stdlib-only module: paths and ports, the single source of truth)

IS_WIN = os.name == "nt"
SYSTEM = platform.system()                      # Windows | Darwin | Linux
ARCH = {"amd64": "x64", "x86_64": "x64", "x64": "x64", "arm64": "arm64", "aarch64": "arm64"}.get(platform.machine().lower(), "")
LLAMA_TAG = "b11966"                            # pinned llama.cpp release that this app was tested with
VENV = ROOT / ".venv"
MIN_PY, MAX_SPEECH_PY = (3, 10), (3, 13)        # PyTorch 2.8 has no wheels for newer Pythons yet

# Files the app needs. (path relative to models/, human name)
CORE_MODELS = [
    ("llm/qwen2.5-1.5b-instruct-q4_k_m.gguf", "Qwen2.5 1.5B chat model"),
    ("vision/SmolVLM-500M-Instruct-Q8_0.gguf", "SmolVLM 500M vision model"),
    ("vision/mmproj-SmolVLM-500M-Instruct-Q8_0.gguf", "SmolVLM vision projector"),
    ("stt/faster-whisper-base/model.bin", "Whisper base (speech-to-text)"),
    ("stt/faster-whisper-base/tokenizer.json", "Whisper base tokenizer"),
    ("tts/en/en_US/lessac/medium/en_US-lessac-medium.onnx", "Piper English voice"),
    ("tts/en/en_US/lessac/medium/en_US-lessac-medium.onnx.json", "Piper English voice config"),
]
# Hugging Face repos the speech helper loads at run time (cached by `sidecar_worker.py --warm`).
SPEECH_REPOS = ["facebook/nllb-200-distilled-600M", "facebook/mms-tts-sna", "multilingual-tts/VITS-OpenBible-Ndebele",
                "fastinom/Ndebele_ASR", "facebook/mms-1b-all"]
SHONA_STT_REPO = "steja/whisper-small-shona"

_results: list[tuple[str, str, str]] = []       # (status, name, detail) for the final table; status ok|skip|warn|fail


# ---- output ------------------------------------------------------------------------------------------------

def say(msg: str = ""):
    print(msg, flush=True)


def step(title: str):
    say(f"\n== {title}")


def record(status: str, name: str, detail: str = ""):
    _results.append((status, name, detail))
    tag = {"ok": "[ ok ]", "skip": "[ -- ]", "warn": "[warn]", "fail": "[FAIL]"}[status]
    say(f"{tag} {name}" + (f": {detail}" if detail else ""))


def run(cmd: list, quiet: bool = False, env: dict | None = None, timeout: float | None = None, **kw) -> subprocess.CompletedProcess:
    """Run a command, streaming its output (so a long pip install shows progress)."""
    cmd = [str(c) for c in cmd]
    if not quiet:
        say("   $ " + " ".join(cmd if len(" ".join(cmd)) < 150 else cmd[:6] + ["..."]))
    return subprocess.run(cmd, env={**os.environ, **(env or {})}, timeout=timeout, cwd=ROOT, **kw)


def probe(cmd: list, timeout: float = 120, env: dict | None = None) -> tuple[bool, str]:
    """Run a command silently. Returns (succeeded, combined output)."""
    try:
        p = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, timeout=timeout, cwd=ROOT, env={**os.environ, **(env or {})})
        return p.returncode == 0, (p.stdout + p.stderr).strip()
    except (OSError, subprocess.TimeoutExpired) as e:
        return False, str(e)


def venv_python(venv: Path) -> Path:
    return venv / ("Scripts/python.exe" if IS_WIN else "bin/python")


def ask(question: str, default: bool = True) -> bool:
    if ARGS.yes or not sys.stdin.isatty():
        return default
    reply = input(f"{question} [{'Y/n' if default else 'y/N'}] ").strip().lower()
    return default if not reply else reply.startswith("y")


def hf_env() -> dict:
    return {"HF_HOME": str(config.SIDECAR_HF_HOME), "HF_HUB_DISABLE_SYMLINKS_WARNING": "1", "PYTHONUTF8": "1"}


# ---- downloads -----------------------------------------------------------------------------------------------

def download(url: str, dest: Path, retries: int = 3):
    """Download with a percentage meter and retries."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "shamwari-setup"})
            with urllib.request.urlopen(req, timeout=60) as r, open(dest, "wb") as f:
                total, got, last = int(r.headers.get("Content-Length", 0)), 0, -1
                while chunk := r.read(1 << 20):
                    f.write(chunk)
                    got += len(chunk)
                    pct = int(got * 100 / total) if total else -1
                    if pct != last and (pct % 10 == 0 or not total):
                        print(f"   {Path(url).name}: {got >> 20} MB" + (f" ({pct}%)" if total else ""), flush=True)
                        last = pct
            return
        except (urllib.error.URLError, OSError, TimeoutError) as e:
            if attempt == retries:
                raise RuntimeError(f"could not download {url}: {e}") from e
            say(f"   download failed ({e}); retrying ({attempt}/{retries - 1})")
            time.sleep(3 * attempt)


def safe_extract(archive: Path, dest: Path):
    """Extract a .zip or .tar.gz, refusing any entry that would land outside dest."""
    dest = dest.resolve()

    def inside(name: str) -> bool:
        return (dest / name).resolve().is_relative_to(dest)

    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as z:
            bad = [n for n in z.namelist() if not inside(n)]
            if bad:
                raise RuntimeError(f"unsafe path in {archive.name}: {bad[0]}")
            z.extractall(dest)
    else:
        with tarfile.open(archive) as t:
            bad = [m.name for m in t.getmembers() if not inside(m.name)]
            if bad:
                raise RuntimeError(f"unsafe path in {archive.name}: {bad[0]}")
            t.extractall(dest, **({"filter": "tar"} if hasattr(tarfile, "tar_filter") else {}))


# ---- 1. Python ----------------------------------------------------------------------------------------------

def step_python():
    step("1/6  Python")
    v = sys.version_info
    if (v.major, v.minor) < MIN_PY:
        record("fail", "Python", f"{v.major}.{v.minor} is too old; install Python {MIN_PY[0]}.{MIN_PY[1]} or newer from python.org")
        raise SystemExit(1)
    record("ok", "Python", f"{v.major}.{v.minor}.{v.micro} ({sys.executable})")


# ---- 2. .venv -----------------------------------------------------------------------------------------------

APP_IMPORTS = "import fastapi, uvicorn, httpx, multipart, faster_whisper, piper, huggingface_hub"


def app_env_ok() -> bool:
    py = venv_python(VENV)
    return py.exists() and probe([py, "-c", APP_IMPORTS])[0]


def step_venv():
    step("2/6  Python environment (.venv)")
    if app_env_ok():
        return record("ok", ".venv", "already set up")
    if ARGS.check:
        return record("fail", ".venv", "missing or incomplete (run `python setup.py`)")
    if not venv_python(VENV).exists():
        if run([sys.executable, "-m", "venv", VENV]).returncode != 0:
            hint = "  On Debian/Ubuntu: sudo apt install python3-venv" if SYSTEM == "Linux" else ""
            record("fail", ".venv", "could not create the virtual environment." + hint)
            raise SystemExit(1)
    py = venv_python(VENV)
    run([py, "-m", "pip", "install", "--upgrade", "pip"])
    if run([py, "-m", "pip", "install", "-r", ROOT / "requirements.txt"]).returncode != 0:
        record("fail", ".venv", "pip could not install requirements.txt (see the messages above)")
        raise SystemExit(1)
    ok, out = probe([py, "-c", APP_IMPORTS])
    record("ok" if ok else "fail", ".venv", "installed" if ok else out[-300:])


# ---- 3. llama.cpp ----------------------------------------------------------------------------------------------

def has_vulkan() -> bool:
    return bool(ctypes.util.find_library("vulkan") or glob.glob("/usr/lib*/**/libvulkan.so*", recursive=True))


def llama_assets(system: str, arch: str, build: str = "auto", vulkan: bool = False, tag: str = LLAMA_TAG) -> list[str]:
    """Names of the llama.cpp release files to download for this platform (a list: CUDA needs a runtime zip too)."""
    if arch not in ("x64", "arm64"):
        raise RuntimeError(f"no prebuilt llama.cpp for {system} on '{platform.machine()}'; build it from source and set SHAMWARI_LLAMA_SERVER")
    if system == "Windows":
        if arch == "arm64":
            return [f"llama-{tag}-bin-win-vulkan-arm64.zip"]
        if build == "cuda":
            return [f"llama-{tag}-bin-win-cuda-12.4-x64.zip", "cudart-llama-bin-win-cuda-12.4-x64.zip"]
        return [f"llama-{tag}-bin-win-{'cpu' if build == 'cpu' else 'vulkan'}-x64.zip"]
    if system == "Darwin":                      # Metal is built in; the same package serves GPU and CPU
        return [f"llama-{tag}-bin-macos-{arch}.tar.gz"]
    if system == "Linux":
        if build == "cuda" and arch == "x64":
            return [f"llama-{tag}-bin-ubuntu-cuda-12.8-x64.tar.gz", f"cudart-llama-{tag}-bin-ubuntu-cuda-12.8-x64.tar.gz"]
        use_vulkan = build == "vulkan" or (build == "auto" and vulkan)
        return [f"llama-{tag}-bin-ubuntu-{'vulkan-' if use_vulkan else ''}{arch}.tar.gz"]
    raise RuntimeError(f"unsupported operating system: {system}")


def llama_ok() -> tuple[bool, str]:
    exe = config.LLAMA_SERVER
    return probe([exe, "--version"], timeout=60) if exe.exists() else (False, "not found")


def step_llama():
    step("3/6  llama.cpp (runs the chat and vision models)")
    ok, out = llama_ok()
    if ok:
        return record("ok", "llama-server", f"{out.splitlines()[-1] if out else 'works'}  ({config.LLAMA_SERVER})")
    if ARGS.check:
        return record("fail", "llama-server", f"{out[:200]} (run `python setup.py`)")
    try:
        assets = llama_assets(SYSTEM, ARCH, ARGS.llama_build, has_vulkan() if SYSTEM == "Linux" else False)
    except RuntimeError as e:
        return record("fail", "llama-server", str(e))
    dest = config.LLAMA_SERVER.parent
    with tempfile.TemporaryDirectory(prefix="shamwari-llama-") as tmp:
        for name in assets:
            archive = Path(tmp) / name
            say(f"   downloading {name}")
            download(f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}/{name}", archive)
            extracted = Path(tmp) / ("x_" + name)
            safe_extract(archive, extracted)
            server = next(extracted.rglob(config.LLAMA_SERVER.name), None)
            root = server.parent if server else extracted
            dest.mkdir(parents=True, exist_ok=True)
            shutil.copytree(root, dest, dirs_exist_ok=True, symlinks=True)   # flatten: files end up beside llama-server
    if not IS_WIN:
        for f in dest.iterdir():
            if f.is_file() and not f.suffix:
                f.chmod(f.stat().st_mode | 0o111)
        if SYSTEM == "Darwin":
            subprocess.run(["xattr", "-dr", "com.apple.quarantine", str(dest)], capture_output=True)
    ok, out = llama_ok()
    if ok:
        record("ok", "llama-server", f"installed to {dest}")
    else:
        hint = ""
        if SYSTEM == "Linux":
            hint = "  Missing shared libraries? Try: sudo apt install libgomp1 libvulkan1  (or use --llama-build cpu)"
        record("fail", "llama-server", f"downloaded but does not run: {out[:250]}{hint}")


def gpu_summary():
    if llama_ok()[0]:
        _, out = probe([config.LLAMA_SERVER, "--list-devices"], timeout=60)
        devs = [ln.strip() for ln in out.splitlines() if ":" in ln and ("MiB" in ln or "GiB" in ln)]
        say("   devices llama.cpp can use: " + ("; ".join(devs) if devs else "none found: it will run on the CPU (slower, works)"))


# ---- 4. models ------------------------------------------------------------------------------------------------

def missing_core_models() -> list[str]:
    return [name for rel, name in CORE_MODELS if not (config.MODELS / rel).exists()]


def step_models():
    step("4/6  Models (chat, vision, speech-to-text, voice: ~1.9 GB)")
    miss = missing_core_models()
    if not miss:
        return record("ok", "core models", f"all {len(CORE_MODELS)} files present in {config.MODELS}")
    if ARGS.check:
        return record("fail", "core models", "missing: " + ", ".join(miss) + " (run `python setup.py`)")
    say("   missing: " + ", ".join(miss))
    if run([venv_python(VENV), ROOT / "scripts" / "download_models.py"], env=hf_env()).returncode != 0:
        return record("fail", "core models", "download failed; re-run `python setup.py` to resume")
    miss = missing_core_models()
    record("ok" if not miss else "fail", "core models", "downloaded" if not miss else "still missing: " + ", ".join(miss))


# ---- 5. speech helper (chiShona + isiNdebele) -------------------------------------------------------------------------

def torch_supported() -> str | None:
    """None if PyTorch 2.8 wheels exist for this machine, else the reason they do not."""
    if (SYSTEM, ARCH) in {("Windows", "x64"), ("Linux", "x64"), ("Linux", "arm64"), ("Darwin", "arm64")}:
        return None
    return f"PyTorch has no wheels for {SYSTEM} on {platform.machine()}"


def find_speech_python() -> Path | None:
    """A Python 3.10-3.13 to build the speech venv with (the current one, or another installed version)."""
    def version_of(exe) -> tuple | None:
        ok, out = probe([exe, "-c", "import sys;print(sys.version_info[0],sys.version_info[1])"], timeout=30)
        return tuple(int(x) for x in out.split()[-2:]) if ok else None

    candidates = [sys.executable]
    candidates += [shutil.which(f"python3.{m}") for m in (13, 12, 11, 10)]
    if IS_WIN and shutil.which("py"):
        for m in (13, 12, 11, 10):
            ok, out = probe(["py", f"-3.{m}", "-c", "import sys;print(sys.executable)"], timeout=30)
            if ok:
                candidates.append(out.splitlines()[-1])
    for exe in filter(None, candidates):
        v = version_of(exe)
        if v and MIN_PY <= v <= MAX_SPEECH_PY:
            return Path(exe)
    return None


def speech_venv_ok() -> bool:
    py = config.SIDECAR_PYTHON
    return py.exists() and probe([py, "-c", "import torch, transformers, TTS, soundfile"], timeout=180)[0]


def hf_cached(repo: str) -> bool:
    return bool(glob.glob(str(config.SIDECAR_HF_HOME / "hub" / f"models--{repo.replace('/', '--')}" / "snapshots" / "*" / "*")))


def shona_stt_ok() -> bool:
    return (config.STT_MODEL_SN / "model.bin").exists()


def speech_state() -> tuple[bool, list[str]]:
    """(everything present?, list of what is missing)"""
    miss = []
    if not speech_venv_ok():
        miss.append("speech venv")
    miss += [f"model {r}" for r in SPEECH_REPOS if not hf_cached(r)]
    if not shona_stt_ok():
        miss.append("Shona speech-to-text model")
    return not miss, miss


def step_speech():
    step("5/6  Speech helper: chiShona and isiNdebele (optional, ~8 GB download)")
    complete, miss = speech_state()
    if complete:
        return record("ok", "speech helper", "venv, models and Shona speech-to-text all present")
    if ARGS.check:
        return record("skip" if len(miss) > 1 and not speech_venv_ok() and not shona_stt_ok() else "warn",
                      "speech helper", "not complete: " + ", ".join(miss) + " (English works without it; run `python setup.py` to add it)")
    if ARGS.english_only or not ask("Install chiShona + isiNdebele support? (about 8 GB download, ~5 GB RAM while running)"):
        return record("skip", "speech helper", "skipped; English works without it. Run `python setup.py` later to add it")
    if reason := torch_supported():
        return record("skip", "speech helper", f"{reason}; English works without it")
    py = find_speech_python()
    if py is None:
        return record("skip", "speech helper", f"needs Python {MIN_PY[0]}.{MIN_PY[1]}-{MAX_SPEECH_PY[0]}.{MAX_SPEECH_PY[1]} "
                      "(PyTorch 2.8 has no wheels for newer versions); install one and re-run `python setup.py`")
    vpy = config.SIDECAR_PYTHON
    venv_dir = vpy.parent.parent
    if not speech_venv_ok():
        if not vpy.exists() and run([py, "-m", "venv", venv_dir]).returncode != 0:
            return record("fail", "speech helper", "could not create the speech venv")
        cpu_index = ["--index-url", "https://download.pytorch.org/whl/cpu"] if SYSTEM in ("Windows", "Linux") else []
        steps = [
            [vpy, "-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel"],
            [vpy, "-m", "pip", "install", "torch==2.8.0", "torchaudio==2.8.0", *cpu_index],
            [vpy, "-m", "pip", "install", "--no-build-isolation", "-r", ROOT / "requirements-speech.txt"],
        ]
        for cmd in steps:
            if run(cmd).returncode != 0:
                return record("fail", "speech helper", "pip failed installing the speech packages (see the messages above)")
    if not shona_stt_ok():
        if not probe([vpy, "-c", "import ctranslate2"])[0]:     # only the one-off conversion needs it
            run([vpy, "-m", "pip", "install", "ctranslate2==4.9.1"])
        say("   converting the Shona Whisper model for faster-whisper (downloads ~1 GB)")
        code = ("import sys; from ctranslate2.converters import TransformersConverter as C; "
                f"C({SHONA_STT_REPO!r}, copy_files=['tokenizer.json', 'preprocessor_config.json']).convert(sys.argv[1], quantization='int8')")
        config.STT_MODEL_SN.parent.mkdir(parents=True, exist_ok=True)
        tmp_out = config.STT_MODEL_SN.with_name(config.STT_MODEL_SN.name + ".partial")
        shutil.rmtree(tmp_out, ignore_errors=True)
        if run([vpy, "-c", code, tmp_out], env=hf_env()).returncode != 0 or not (tmp_out / "model.bin").exists():
            shutil.rmtree(tmp_out, ignore_errors=True)
            return record("fail", "Shona speech-to-text", "conversion failed (see the messages above)")
        shutil.rmtree(config.STT_MODEL_SN, ignore_errors=True)
        tmp_out.rename(config.STT_MODEL_SN)
    say("   loading every speech model once (downloads ~7 GB the first time; this is the slow part)")
    code = run([vpy, "-X", "utf8", ROOT / "app" / "sidecar_worker.py", "--warm"], env=hf_env()).returncode
    complete, miss = speech_state()
    if code == 0 and complete:
        record("ok", "speech helper", "installed; every model loaded and produced output")
    else:
        record("fail", "speech helper", "a model failed to load: " + (", ".join(miss) or "see the messages above") +
               ". Re-run `python setup.py` to resume.")


# ---- 6. verification ------------------------------------------------------------------------------------------------

def step_verify():
    step("6/6  Verification")
    py = venv_python(VENV)
    if app_env_ok():
        ok, out = probe([py, "-c", "from app import models, server; print('app imports ok')"], timeout=120)
        record("ok" if ok else "fail", "app imports", "the server module loads" if ok else out[-300:])
    gpu_summary()
    if SYSTEM == "Linux" and not shutil.which("bash"):
        record("warn", "bash", "not found: the agent's terminal tool needs a shell")
    if SYSTEM != "Windows" and not shutil.which("ffmpeg"):
        record("skip", "ffmpeg", "not needed: audio decoding is built into the Python packages")


# ---- main ---------------------------------------------------------------------------------------------------------------

def summary() -> int:
    say("\n" + "=" * 70)
    fails = [r for r in _results if r[0] == "fail"]
    for status, name, detail in _results:
        tag = {"ok": "ok  ", "skip": "skip", "warn": "warn", "fail": "FAIL"}[status]
        say(f"  {tag}  {name}" + (f"  - {detail[:110]}" if status != "ok" else ""))
    say("=" * 70)
    if fails:
        say("Setup is NOT complete. Fix the items marked FAIL, then run `python setup.py` again.")
        return 1
    start = "start.bat" if IS_WIN else "./start.sh"
    say("Everything required is in place." if not ARGS.check else "Check passed: everything required is in place.")
    say(f"Start Shamwari with:  {start}   then open http://127.0.0.1:{config.PORT}")
    optional = [r for r in _results if r[0] in ("skip", "warn")]
    if optional:
        say("Optional parts not installed: " + ", ".join(r[1] for r in optional) + ".")
    return 0


def main(argv=None) -> int:
    global ARGS
    ap = argparse.ArgumentParser(description="Shamwari first-time setup and health check (Windows, macOS, Linux).")
    ap.add_argument("--check", action="store_true", help="verify only; install and download nothing")
    ap.add_argument("--yes", "-y", action="store_true", help="no questions: install everything including Shona and Ndebele")
    ap.add_argument("--english-only", action="store_true", help="skip the Shona/Ndebele speech helper")
    ap.add_argument("--llama-build", choices=["auto", "cpu", "vulkan", "cuda"], default="auto",
                    help="llama.cpp build: auto = Vulkan on Windows, Vulkan on Linux if its loader is installed, Metal on macOS")
    ARGS = ap.parse_args(argv)
    say(f"Shamwari setup - {SYSTEM} {platform.machine()}, Python {platform.python_version()}" + ("  (check only)" if ARGS.check else ""))
    step_python()
    step_venv()
    step_llama()
    step_models()
    step_speech()
    step_verify()
    return summary()


ARGS: argparse.Namespace

if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        say("\nInterrupted. Run `python setup.py` again to resume.")
        sys.exit(130)
