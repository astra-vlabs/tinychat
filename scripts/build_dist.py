"""Build the portable Windows package in dist/. It runs on a PC with nothing installed.

    .venv\\Scripts\\python scripts\\build_dist.py

dist/
  start.bat, shamwari.cfg, README.txt  launcher, settings and instructions (from packaging/)
  runtime/    the official embeddable CPython matching .venv, plus the app's packages from .venv
  app/        Shamwari compiled to bytecode (.pyc, no source) and the web UI (static/index.html)
  bin/        llama-server.exe and the DLLs it loads
  models/     the four models
  workspace/  the agent's default folder (data/ and logs/ are created on the first start)

Afterwards it checks that no source or development files were copied, that every DLL the programs import
ships in dist/ or is part of Windows, and that the bundled runtime can import the whole app.
"""
import ctypes
import os
import platform
import py_compile
import shutil
import struct
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIST = ROOT / "dist"
CACHE = ROOT / "build" / "cache"
SITE = ROOT / ".venv" / "Lib" / "site-packages"
LLAMA = ROOT / "bin" / "llama.cpp"
SYSTEM32 = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32"
VERSION = platform.python_version()  # the wheels in .venv are built for this CPython
TAG = f"python{sys.version_info.major}{sys.version_info.minor}"
EMBED_URL = f"https://www.python.org/ftp/python/{VERSION}/python-{VERSION}-embed-amd64.zip"

# The Visual C++ runtime isn't part of a clean Windows install, so it ships next to the programs that use it.
VC_RUNTIME = {"msvcp140.dll", "msvcp140_1.dll", "msvcp140_2.dll", "msvcp140_atomic_wait.dll",
              "msvcp140_codecvt_ids.dll", "vcruntime140.dll", "vcruntime140_1.dll", "concrt140.dll", "vcomp140.dll"}
# Installed with GPU drivers. Without it llama.cpp skips its Vulkan backend and runs on the CPU.
DRIVER = {"vulkan-1.dll"}
DEV_PACKAGES = {"pip"}  # in .venv but never imported by the app
CLEAN_PATH = os.pathsep.join([str(SYSTEM32), str(SYSTEM32.parent), str(SYSTEM32 / "WindowsPowerShell" / "v1.0")])


def step(text: str):
    print(f"\n== {text}", flush=True)


def runtime():
    step(f"runtime: embeddable CPython {VERSION}")
    archive = CACHE / f"python-{VERSION}-embed-amd64.zip"
    if not archive.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        print(f"downloading {EMBED_URL}")
        urllib.request.urlretrieve(EMBED_URL, archive.with_suffix(".part"))
        archive.with_suffix(".part").replace(archive)
    rt = DIST / "runtime"
    with zipfile.ZipFile(archive) as z:
        z.extractall(rt)
    # Paths are relative to runtime/. The ._pth file also makes the runtime ignore PYTHONPATH, PYTHONHOME and
    # the registry, so another Python on the PC can't interfere.
    (rt / f"{TAG}._pth").write_text(f"{TAG}.zip\n.\nLib\\site-packages\nimport site\n")
    py_compile.compile(str(ROOT / "scripts" / "runtime_site.py"), cfile=str(rt / "sitecustomize.pyc"),
                       dfile="sitecustomize.py", doraise=True)

    def skip(folder, names):
        top = Path(folder) == SITE
        return {n for n in names if n == "__pycache__" or n.endswith(".pyc") or top and (
            n.startswith("~") or n in DEV_PACKAGES or n.endswith(".dist-info") and n.split("-")[0] in DEV_PACKAGES)}

    shutil.copytree(SITE, rt / "Lib" / "site-packages", ignore=skip)
    # Precompile so the first start doesn't, and so nothing needs writing next to the libraries later. Unchecked
    # hashes: the bytecode is used even when copying the folder changes the files' timestamps.
    result = subprocess.run([str(rt / "python.exe"), "-m", "compileall", "-q", "-j", "0",
                             "--invalidation-mode", "unchecked-hash", "Lib\\site-packages"],
                            cwd=rt, capture_output=True, text=True)
    if result.returncode:
        print("compileall warnings (files that don't compile are skipped by Python too):\n" + result.stdout[-2000:])


def app():
    step("app: compiling to bytecode")
    out = DIST / "app"
    out.mkdir(parents=True)
    for src in sorted((ROOT / "app").glob("*.py")):
        # Sourceless .pyc next to where the .py was: Python imports these directly.
        py_compile.compile(str(src), cfile=str(out / f"{src.stem}.pyc"), dfile=f"app\\{src.name}", doraise=True)
        print(f"  app\\{src.stem}.pyc")
    shutil.copytree(ROOT / "app" / "static", out / "static")


def llama():
    step("bin: llama-server and its DLLs")
    out = DIST / "bin" / "llama.cpp"
    out.mkdir(parents=True)
    files = {p.name.lower(): p for p in LLAMA.iterdir() if p.is_file()}
    # ggml backends (CPU variants, Vulkan, RPC) are loaded at runtime, so they're never in an import table.
    wanted = {"llama-server.exe"} | {n for n in files if n.startswith("ggml") and n.endswith(".dll")}
    todo = list(wanted)
    while todo:
        for dep in pe_imports(files[todo.pop()]):
            if dep.lower() in files and dep.lower() not in wanted:
                wanted.add(dep.lower())
                todo.append(dep.lower())
    wanted |= {n for n in files if n.startswith("license")}
    for name in sorted(wanted):
        shutil.copy2(files[name], out / files[name].name)
    print(f"  {len(wanted)} of {len(files)} files: " + ", ".join(sorted(n for n in wanted if not n.startswith("ggml-cpu-"))))


def models():
    step("models")
    shutil.copytree(ROOT / "models", DIST / "models", ignore=shutil.ignore_patterns(".cache", "*.lock", "*.incomplete"))


def launcher():
    step("launcher, settings, readme")
    for name in ("start.bat", "shamwari.cfg", "README.txt"):
        text = (ROOT / "packaging" / name).read_text(encoding="utf-8")
        (DIST / name).write_bytes(text.replace("\r\n", "\n").replace("\n", "\r\n").encode("utf-8"))  # cmd needs CRLF
    (DIST / "workspace").mkdir()


# ---- DLL checks ------------------------------------------------------------------------------------

def pe_imports(path: Path) -> list[str]:
    """Names of the DLLs a PE file imports, including delay-loaded ones."""
    data = path.read_bytes()
    pe = struct.unpack_from("<I", data, 0x3C)[0]
    if data[pe:pe + 4] != b"PE\0\0":
        return []
    count, opt_size = struct.unpack_from("<H", data, pe + 6)[0], struct.unpack_from("<H", data, pe + 20)[0]
    opt = pe + 24
    dirs = opt + (112 if struct.unpack_from("<H", data, opt)[0] == 0x20B else 96)
    sections = [struct.unpack_from("<IIII", data, opt + opt_size + 40 * i + 8) for i in range(count)]

    def offset(rva):
        for vsize, va, raw_size, raw in sections:
            if va <= rva < va + max(vsize, raw_size):
                return rva - va + raw
        raise ValueError(f"{path.name}: RVA {rva:#x} is outside every section")

    names = []
    for index, size, name_at in ((1, 20, 12), (13, 32, 4)):  # import table, delay-load import table
        rva = struct.unpack_from("<I", data, dirs + 8 * index)[0]
        at = offset(rva) if rva else None
        while at is not None and (name_rva := struct.unpack_from("<I", data, at + name_at)[0]):
            start = offset(name_rva)
            names.append(data[start:data.index(b"\0", start)].decode("ascii", "replace"))
            at += size
    return names


def file_version(path: Path) -> tuple:
    size = ctypes.windll.version.GetFileVersionInfoSizeW(str(path), None)
    buf = ctypes.create_string_buffer(size)
    ctypes.windll.version.GetFileVersionInfoW(str(path), 0, size, buf)
    ptr, length = ctypes.c_void_p(), ctypes.c_uint()
    ctypes.windll.version.VerQueryValueW(buf, "\\", ctypes.byref(ptr), ctypes.byref(length))
    ms, ls = struct.unpack_from("<II", ctypes.string_at(ptr.value, length.value), 8)
    return ms >> 16, ms & 0xFFFF, ls >> 16, ls & 0xFFFF


def dlls():
    step("checking DLL dependencies")

    def binaries():
        return [p for p in DIST.rglob("*") if p.suffix.lower() in (".exe", ".dll", ".pyd")]

    def program_dir(binary: Path) -> Path:
        # Windows looks for a DLL's dependencies in the folder of the program that loaded it.
        return DIST / "runtime" if DIST / "runtime" in binary.parents else binary.parent

    # 1. Ship the Visual C++ runtime app-local, as one consistent version per program folder.
    for binary in binaries():
        for dep in map(str.lower, pe_imports(binary)):
            if dep in VC_RUNTIME and not (binary.parent / dep).exists():
                folder = program_dir(binary)
                for name in {dep, "vcruntime140.dll", "vcruntime140_1.dll"}:
                    target = folder / name
                    if not target.exists() or file_version(SYSTEM32 / name) > file_version(target):
                        shutil.copy2(SYSTEM32 / name, target)
                        print(f"  {target.relative_to(DIST)} {'.'.join(map(str, file_version(target)))}")

    # 2. Every import must now resolve inside dist/ or to Windows itself.
    files = {p.name.lower() for p in binaries()}
    system, driver, missing = set(), set(), []
    for binary in binaries():
        for dep in map(str.lower, pe_imports(binary)):
            if dep.startswith(("api-ms-win-", "ext-ms-")) or dep in files and dep not in VC_RUNTIME:
                continue
            if dep in VC_RUNTIME:
                if not ((binary.parent / dep).exists() or (program_dir(binary) / dep).exists()):
                    missing.append(f"{binary.relative_to(DIST)} -> {dep}")
            elif dep in DRIVER:
                driver.add(dep)
            elif (SYSTEM32 / dep).exists():
                system.add(dep)
            else:
                missing.append(f"{binary.relative_to(DIST)} -> {dep}")
    print(f"  Windows DLLs used: {', '.join(sorted(system))}")
    print(f"  from the GPU driver if present: {', '.join(sorted(driver))}")
    if missing:
        raise SystemExit("Unresolved DLL imports:\n  " + "\n  ".join(missing))
    print("  all other imports ship in dist/")


def verify():
    step("verifying the package")
    leftovers = [str(p.relative_to(DIST)) for p in (DIST / "app").rglob("*.py")]
    leftovers += [n for n in ("tests", "scripts", "todo", "packaging", "build", ".venv", "README.md", "requirements.txt")
                  if (DIST / n).exists()]
    if leftovers:
        raise SystemExit(f"source or development files in dist/: {leftovers}")
    print("  no source or development files")
    # Import the whole app with the bundled runtime, from a clean environment like a fresh PC's.
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith(("PYTHON", "VIRTUAL_ENV", "SHAMWARI"))}
    env["PATH"] = CLEAN_PATH
    code = ("import sys, app.server, faster_whisper, piper, av, ctranslate2, onnxruntime; "
            "assert all(p.lower().startswith(sys.argv[1].lower()) for p in sys.path), sys.path; "
            "print('  imports OK with', sys.executable.removeprefix(sys.argv[1]), sys.version.split()[0])")
    subprocess.run([str(DIST / "runtime" / "python.exe"), "-c", code, str(DIST)], cwd=DIST, env=env, check=True)
    before = {"start.bat", "shamwari.cfg", "README.txt", "runtime", "app", "bin", "models", "workspace"}
    extra = {p.name for p in DIST.iterdir()} - before
    if extra:
        raise SystemExit(f"importing the app created {extra} in dist/")


def report():
    step("done")
    total = 0
    for p in sorted(DIST.iterdir()):
        size = p.stat().st_size if p.is_file() else sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
        total += size
        print(f"  {p.name:<14}{size / 1e6:>9.1f} MB")
    print(f"  {'total':<14}{total / 1e6:>9.1f} MB in {DIST}")


if __name__ == "__main__":
    sys.stdout.reconfigure(line_buffering=True)  # keep our lines in order with the subprocesses' output
    if DIST.exists():
        shutil.rmtree(DIST)
    DIST.mkdir()
    runtime()
    app()
    llama()
    models()
    launcher()
    dlls()
    verify()
    report()
