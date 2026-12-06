"""The agent's tools (terminal, files, webcam) and the safety policy that decides which calls
run straight away, which need the user's approval, and which are refused outright."""
import asyncio
import base64
import codecs
import functools
import os
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from . import config

TOOLS = [
    {"type": "function", "function": {
        "name": "run_command",
        "description": "Run a shell command in the workspace and get its output and exit code. Use it to run scripts "
                       "and programs, use git, python, pip or npm, search files, or check the system.",
        "parameters": {"type": "object", "properties": {
            "command": {"type": "string", "description": "The command to run"}}, "required": ["command"]}}},
    {"type": "function", "function": {
        "name": "list_directory",
        "description": "List the files and folders in a directory.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string", "description": "Directory path, relative to the workspace (default '.')"}}}}},
    {"type": "function", "function": {
        "name": "read_file",
        "description": "Read a text file and return its contents with line numbers.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string", "description": "File path, relative to the workspace"}}, "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "write_file",
        "description": "Create a text file, or replace an existing one, with the given content.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string", "description": "File path, relative to the workspace"},
            "content": {"type": "string", "description": "The full file content"}}, "required": ["path", "content"]}}},
    {"type": "function", "function": {
        "name": "delete_file",
        "description": "Delete a file or folder. The user is always asked to approve this first.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string", "description": "File or folder path, relative to the workspace"}}, "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "look_at_webcam",
        "description": "Take a photo with the user's webcam right now and get a description of it. Use it whenever "
                       "the user asks what you can see, about themselves, or about anything they hold up or that is "
                       "in front of the webcam.",
        "parameters": {"type": "object", "properties": {
            "question": {"type": "string", "description": "What to look for (optional)"}}}}},
]

MODEL_OUTPUT_LIMIT = 3000   # chars of tool output the LLM sees (head + tail)
UI_OUTPUT_LIMIT = 200_000   # chars of command output kept for the UI


# ---- shell ---------------------------------------------------------------------------------------

def find_shell() -> tuple[str, list[str]]:
    """Git Bash if installed (small models write far better bash than PowerShell), else PowerShell.
    SHAMWARI_SHELL=powershell forces PowerShell; SHAMWARI_SHELL=<path to bash.exe> picks a specific bash."""
    powershell = ("PowerShell", ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command"])
    if config.SHELL.lower() == "powershell":
        return powershell
    if config.SHELL:
        return "Git Bash", [config.SHELL, "-c"]
    candidates = []
    git = shutil.which("git")
    if git:
        root = Path(git).resolve().parent.parent  # ...\Git\cmd\git.exe -> ...\Git
        candidates.append(root / "bin" / "bash.exe")
    candidates += [Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Git" / "bin" / "bash.exe",
                   Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Git" / "bin" / "bash.exe"]
    for c in candidates:
        if c.is_file():
            return "Git Bash", [str(c), "-c"]
    if os.name != "nt" and shutil.which("bash"):
        return "bash", [shutil.which("bash"), "-c"]
    return powershell


SHELL_NAME, SHELL_ARGV = find_shell()
ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]|\x1b\][^\x07]*\x07")


# ---- safety policy -------------------------------------------------------------------------------

@dataclass
class Verdict:
    level: str          # "auto" | "approve" | "block"
    reason: str = ""


BLOCKED = [
    (r"\brm\s+(-[a-z]*\s+)*-[a-z]*r[a-z]*\s+(-[a-z]+\s+)*[\"']?(/|/\*|~|~/|\$home|/c/?|[a-z]:[\\/]?\*?)[\"']?(\s|$)", "Recursively deletes a whole drive or home folder"),
    (r"\bremove-item\b.*\b[a-z]:\\?\s*(-|$).*-recurse|\bremove-item\b.*-recurse.*\b[a-z]:\\?(\s|$)", "Recursively deletes a whole drive"),
    (r"\b(del|erase)\b.*\s/s\b.*\b[a-z]:\\(\*|\s|$)", "Deletes everything on a drive"),
    (r"\bformat(\.com)?\s+[a-z]:", "Formats a drive"),
    (r"\b(mkfs|diskpart|bcdedit|fdisk)\b", "Changes disks or boot configuration"),
    (r"\bdd\b.*\bof=/dev/", "Overwrites a raw disk"),
    (r"\bvssadmin\b.*\bdelete\b|\bcipher\b.*\s/w", "Destroys backups or wipes free space"),
    (r":\(\)\s*\{\s*:\|:&\s*\};:", "Fork bomb"),
    (r"\breg(\.exe)?\s+delete\s+hk(lm|ey_local_machine)", "Deletes system registry keys"),
]

SECRETS = re.compile(
    r"(^|[\\/\s\"'=])(\.env(\.[\w-]+)?|\.ssh|id_rsa|id_ed25519|id_ecdsa|\.aws|\.azure|\.kube|\.docker[\\/]config\.json|"
    r"\.git-credentials|\.npmrc|\.pypirc|\.netrc|credentials?(\.json)?|secrets?(\.\w+)?|.*\.(pem|key|pfx|p12|kdbx|ppk)|"
    r"login data|cookies|wallet\.dat|etc[\\/]shadow|config[\\/]sam)($|[\\/\s\"'])", re.I)
SECRET_VARS = re.compile(r"\$\{?\w*(key|token|secret|passw|pwd|credential|auth)\w*", re.I)
ENV_DUMP = re.compile(r"^\s*(env|printenv|set|export\s+-p|declare\s+-x|gci\s+env:|get-childitem\s+env:|dir\s+env:)\s*$", re.I)

READ_ONLY = {
    "ls", "dir", "pwd", "cd", "cat", "type", "head", "tail", "wc", "grep", "egrep", "fgrep", "rg", "findstr", "which",
    "where", "whoami", "hostname", "echo", "printf", "date", "tree", "file", "stat", "du", "df", "uname", "sort", "uniq",
    "cut", "tr", "basename", "dirname", "realpath", "readlink", "nvidia-smi", "ipconfig", "systeminfo", "tasklist", "ps",
    "true", "false", "test", "[", "diff", "cmp", "md5sum", "sha1sum", "sha256sum", "nproc", "free", "uptime", "column",
    "nl", "seq", "sleep", "mkdir", "md", "touch", "ver", "get-childitem", "gci", "get-content", "gc", "get-location",
    "get-item", "get-process", "get-service", "get-date", "test-path", "select-string", "sls", "measure-object",
    "sort-object", "select-object", "format-table", "format-list", "where-object", "get-command", "resolve-path",
    "get-filehash", "get-computerinfo", "write-output", "write-host",
}
RUNTIMES = {"python", "python3", "py", "node", "npm", "npx", "pip", "pip3", "java", "javac", "dotnet", "go", "cargo",
            "rustc", "gcc", "g++", "clang", "ruby", "perl", "php", "deno", "bun", "yarn", "pnpm", "uv", "conda", "flutter",
            "dart", "make", "cmake", "docker", "kubectl", "terraform", "gradle", "mvn"}
VERSION_ARGS = {"--version", "-v", "-V", "version", "--help", "-h"}
GIT_READ = {"status", "log", "diff", "show", "rev-parse", "ls-files", "describe", "blame", "shortlog", "remote", "branch",
            "tag", "config", "grep", "reflog", "ls-tree", "cat-file", "whatchanged", "version", "--version", "help"}
REASONS = [
    (r"^(rm|rmdir|rd|del|erase|unlink|remove-item|ri|shred)$", "Deletes files"),
    (r"^(mv|move|move-item|ren|rename|rename-item)$", "Moves or renames files"),
    (r"^(cp|copy|xcopy|robocopy|copy-item|tee|set-content|add-content|out-file|clear-content|new-item|truncate)$", "Writes or overwrites files"),
    (r"^(chmod|chown|icacls|takeown|attrib|setfacl)$", "Changes file permissions"),
    (r"^(kill|pkill|killall|taskkill|stop-process)$", "Stops running programs"),
    (r"^(shutdown|reboot|restart-computer|stop-computer|logoff)$", "Shuts down or restarts the computer"),
    (r"^(curl|wget|invoke-webrequest|iwr|invoke-restmethod|irm|ssh|scp|sftp|ftp|nc|ncat|telnet|rsync|ping|nslookup|tracert)$", "Uses the network"),
    (r"^(reg|regedit|set-itemproperty|new-itemproperty|setx|sc|net|netsh|schtasks|set-service|stop-service|start-service|bcdedit)$", "Changes system settings"),
    (r"^(winget|choco|scoop|apt|apt-get|brew|msiexec)$", "Installs or removes software"),
    (r"^(sudo|runas|start-process|start|invoke-expression|iex|bash|sh|zsh|cmd|powershell|pwsh|wsl|eval|exec|source|\.|xargs)$", "Runs other commands"),
]


def _segments(command: str) -> list[str]:
    # Split on pipes and command separators (outside quotes, roughly) to check each program in the chain.
    return [s.strip() for s in re.split(r"\|\|?|&&|;|\n|(?<![>&\d])&(?![>&])", command) if s.strip()]


def _words(segment: str) -> list[str]:
    try:
        words = shlex.split(segment, posix=True)
    except ValueError:
        words = segment.split()
    while words and re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", words[0]):  # FOO=bar cmd
        words.pop(0)
    return words


def _segment_verdict(segment: str) -> Verdict:
    words = _words(segment)
    if not words:
        return Verdict("auto")
    prog = Path(words[0].replace("\\", "/")).name.lower().removesuffix(".exe")
    args = words[1:]
    if prog in RUNTIMES:
        if len(args) == 1 and args[0] in VERSION_ARGS or (prog in ("pip", "pip3") and args[:1] in (["list"], ["show"], ["freeze"])) \
                or (prog in ("npm", "yarn", "pnpm") and args[:1] in (["ls"], ["list"])):
            return Verdict("auto")
        if prog in ("pip", "pip3", "npm", "yarn", "pnpm", "uv", "conda") and any(a in ("install", "add", "uninstall", "remove", "update", "upgrade") for a in args):
            return Verdict("approve", "Installs or removes software")
        return Verdict("approve", "Runs a program or script")
    if prog == "git":
        sub = next((a for a in args if not a.startswith("-")), "status")
        destructive_flag = any(a in ("-d", "-D", "-m", "-M", "--delete", "--move", "--force", "-f", "--set-url", "add", "remove", "rm", "rename", "--unset", "--global", "--system") for a in args[1:])
        if sub == "config" and not any(a in ("--get", "--get-all", "--list", "-l", "--show-origin", "--get-regexp") for a in args):
            return Verdict("approve", "Changes git settings")
        if sub in GIT_READ and not (sub in ("branch", "tag", "remote", "config") and destructive_flag) \
                and not (sub in ("tag", "branch") and len([a for a in args[1:] if not a.startswith("-")]) > 0):
            return Verdict("auto")
        return Verdict("approve", "Changes the git repository" if sub not in ("push", "pull", "fetch", "clone") else "Uses the network")
    if prog == "find" and any(a in ("-delete", "-exec", "-execdir", "-ok", "-okdir", "-fprint", "-fprintf", "-fls") for a in args):
        return Verdict("approve", "Runs actions on found files")
    if prog == "sed" and any(a.startswith("-i") or a == "--in-place" for a in args):
        return Verdict("approve", "Edits files in place")
    if prog in READ_ONLY or prog == "find" or prog == "sed" or prog == "awk" and "system(" not in segment:
        return Verdict("auto")
    for pattern, reason in REASONS:
        if re.match(pattern, prog):
            return Verdict("approve", reason)
    return Verdict("approve", f"`{prog}` isn't on the read-only list")


def assess_command(command: str, ask_every_command: bool = False) -> Verdict:
    low = command.lower()
    for pattern, reason in BLOCKED:
        if re.search(pattern, low):
            return Verdict("block", reason)
    if ENV_DUMP.match(command) or SECRETS.search(command) or SECRET_VARS.search(command):
        return Verdict("approve", "May reveal passwords, keys or other secrets")
    if re.search(r"`|\$\(", command):
        return Verdict("approve", "Runs nested commands")
    # Output redirection writes files (but 2>&1 and >/dev/null / >nul don't).
    if re.search(r"(?<![0-9&])>>?(?!&)(?!\s*(/dev/null|nul)\b)|\d>(?!&|\s*(/dev/null|nul)\b)|&>>?(?!\s*(/dev/null|nul)\b)", command):
        return Verdict("approve", "Writes output to a file")
    for seg in _segments(command):
        verdict = _segment_verdict(seg)
        if verdict.level != "auto":
            return verdict
    if ask_every_command:
        return Verdict("approve", "You asked to approve every command")
    return Verdict("auto")


# ---- paths ---------------------------------------------------------------------------------------

def resolve_path(path: str, workspace: Path) -> Path:
    p = (path or ".").strip().strip("\"'")
    m = re.match(r"^/([a-zA-Z])(/|$)(.*)", p)  # Git Bash style /c/Users -> C:/Users
    if m and os.name == "nt":
        p = f"{m.group(1).upper()}:/{m.group(3)}"
    p = os.path.expandvars(os.path.expanduser(p))
    full = Path(p) if Path(p).is_absolute() else workspace / p
    return full.resolve()


def inside(path: Path, folder: Path) -> bool:
    try:
        path.relative_to(folder.resolve())
        return True
    except ValueError:
        return False


def _protected(path: Path) -> bool:
    """Drive roots, the home folder and system folders are never deleted."""
    system = [Path(p).resolve() for v in ("SystemRoot", "ProgramFiles", "ProgramFiles(x86)", "ProgramData") if (p := os.environ.get(v))]
    return (path == Path(path.anchor) or path == Path.home().resolve()
            or any(inside(path, s) or inside(s, path) for s in system))  # a system folder, inside one, or a parent of one


def assess_file(tool: str, path: Path, workspace: Path, ask_every_command: bool) -> Verdict:
    if tool == "delete_file":
        if _protected(path) or (path != workspace.resolve() and inside(workspace, path)):  # also: a parent of the workspace
            return Verdict("block", f"Deleting {path} could destroy the system or your files")
        if path.is_dir():
            return Verdict("approve", f"Deletes the folder {path.name or path} and everything in it")
        return Verdict("approve", f"Deletes {path.name}")
    if SECRETS.search(str(path)):
        return Verdict("approve", "May reveal passwords, keys or other secrets")
    if tool == "write_file":
        if path.exists():
            return Verdict("approve", f"Overwrites {path.name}")
        if not inside(path, workspace):
            return Verdict("approve", "Writes outside the workspace")
        if ask_every_command:
            return Verdict("approve", "You asked to approve every change")
    return Verdict("auto")


def clip_for_model(text: str, limit: int = MODEL_OUTPUT_LIMIT) -> str:
    if len(text) <= limit:
        return text
    half = limit // 2
    return f"{text[:half]}\n... [{len(text) - limit} characters omitted] ...\n{text[-half:]}"


# ---- terminal ------------------------------------------------------------------------------------

async def run_command(command: str, cwd: Path, timeout: int = config.COMMAND_TIMEOUT):
    """Run a command, yielding ("output", text) chunks as they arrive, then ("exit", code, timed_out)."""
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8", "NO_COLOR": "1", "TERM": "dumb",
           "GIT_PAGER": "cat", "PAGER": "cat", "GIT_TERMINAL_PROMPT": "0", "LANG": "C.UTF-8", "PATH": command_path()}
    argv = [*SHELL_ARGV, bash_paths(command) if SHELL_NAME == "Git Bash" else command]
    if SHELL_NAME == "PowerShell":
        # Errors print as their plain message (not PowerShell's multi-line error records), and a failed cmdlet
        # exits 1 so the agent sees it failed. Native programs' stderr lines are output, not failures.
        argv[-1] = ("[Console]::OutputEncoding=[Text.Encoding]::UTF8; $ProgressPreference='SilentlyContinue'; "
                    "$global:LASTEXITCODE=0; $failed=$false; "
                    f"& {{ {command} }} 2>&1 | ForEach-Object {{ if ($_ -is [Management.Automation.ErrorRecord]) {{ "
                    "if ($_.FullyQualifiedErrorId -notlike 'NativeCommandError*') { $failed=$true }; $_.ToString() } "
                    "else { $_ } } | Out-String -Width 200 -Stream; "
                    "if ($LASTEXITCODE) { exit $LASTEXITCODE }; if ($failed) { exit 1 }")
    cwd.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(argv, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue()

    def pump():  # a thread, so this works whichever asyncio loop uvicorn picked
        decoder = codecs.getincrementaldecoder("utf-8")("replace")
        while chunk := proc.stdout.read1(4096):
            loop.call_soon_threadsafe(queue.put_nowait, decoder.decode(chunk))
        loop.call_soon_threadsafe(queue.put_nowait, None)

    threading.Thread(target=pump, daemon=True).start()
    deadline = time.monotonic() + timeout
    timed_out = False
    try:
        while True:
            try:
                chunk = await asyncio.wait_for(queue.get(), max(0.1, deadline - time.monotonic()))
            except asyncio.TimeoutError:
                timed_out = True
                _kill_tree(proc)
                break
            if chunk is None:
                break
            yield ("output", ANSI.sub("", chunk).replace("\r\n", "\n"))
        code = await asyncio.to_thread(proc.wait)
        yield ("exit", code, timed_out)
    finally:
        if proc.poll() is None:  # cancelled (user pressed Stop or closed the page)
            _kill_tree(proc)


@functools.cache
def command_path() -> str:
    """PATH for the agent's commands. On a PC without Python (or with only the Microsoft Store shortcut), the
    Python that runs Shamwari stands in, so the agent can still run the scripts it writes."""
    path = os.environ.get("PATH", "")
    python = shutil.which("python")
    try:
        works = bool(python) and subprocess.run([python, "-c", "pass"], capture_output=True, timeout=15).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        works = False
    return path if works else os.pathsep.join([str(Path(sys.executable).parent), path])


def _kill_tree(proc: subprocess.Popen):
    if os.name == "nt":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True)
    else:
        proc.kill()


# ---- files ---------------------------------------------------------------------------------------

def list_directory(path: Path, limit: int = 200) -> str:
    if not path.exists():
        raise FileNotFoundError(f"No such folder: {path}")
    if not path.is_dir():
        raise NotADirectoryError(f"Not a folder: {path}")
    entries = sorted(path.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
    lines = []
    for p in entries[:limit]:
        try:
            lines.append(f"{p.name}/" if p.is_dir() else f"{p.name}  ({_human(p.stat().st_size)})")
        except OSError:
            lines.append(p.name)
    more = f"\n... and {len(entries) - limit} more" if len(entries) > limit else ""
    return f"{path}\n" + ("\n".join(lines) or "(empty folder)") + more


def read_file(path: Path, max_chars: int = 60_000) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"No such file: {path}")
    raw = path.read_bytes()[:max_chars + 1]
    if b"\x00" in raw[:4096]:
        raise ValueError(f"{path.name} looks like a binary file ({_human(path.stat().st_size)}), not text")
    text = raw.decode("utf-8", errors="replace")
    truncated = len(raw) > max_chars
    body = "\n".join(f"{i:4}  {line}" for i, line in enumerate(text[:max_chars].splitlines(), 1))
    return body + ("\n... (file truncated)" if truncated else "")


def delete_file(path: Path) -> str:
    if not path.exists():
        raise FileNotFoundError(f"Nothing to delete: {path} doesn't exist")
    if path.is_dir():
        count = sum(1 for _ in path.rglob("*"))
        shutil.rmtree(path)
        return f"Deleted folder {path} ({count} items inside)"
    path.unlink()
    return f"Deleted {path}"


def bash_paths(command: str) -> str:
    """Git Bash treats backslashes as escapes, so C:\\Users\\x becomes C:Usersx. Use C:/Users/x instead."""
    return re.sub(r"\b[A-Za-z]:\\[^\s\"'`|;&<>]*", lambda m: m.group(0).replace("\\", "/"), command)


def write_file(path: Path, content: str) -> str:
    existed = path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8", newline="\n")
    return f"{'Replaced' if existed else 'Created'} {path} ({_human(len(content.encode()))}, {content.count(chr(10)) + 1} lines)"


def _human(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024


# ---- webcam --------------------------------------------------------------------------------------

FRAME_LIMIT = 8_000_000  # bytes; a 1280x720 JPEG from the browser is ~150 KB


def check_frame(data_url: str) -> bytes:
    """Validate a webcam photo sent by the browser (a data: URL) and return its bytes."""
    m = re.match(r"data:image/(jpeg|png|webp);base64,", data_url or "")
    if not m:
        raise ValueError("the browser didn't send a JPEG, PNG or WebP image")
    try:
        raw = base64.b64decode(data_url[m.end():], validate=True)
    except ValueError:
        raise ValueError("the photo from the browser is corrupted")
    magic = {"jpeg": b"\xff\xd8", "png": b"\x89PNG", "webp": b"RIFF"}[m.group(1)]
    if not raw.startswith(magic):
        raise ValueError("the photo from the browser is corrupted")
    if len(raw) > FRAME_LIMIT:
        raise ValueError(f"the photo is too large ({_human(len(raw))})")
    return raw
