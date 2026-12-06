"""Safety-policy table tests. Run: .venv\\Scripts\\python -m tests.test_policy  (or pytest)."""
from pathlib import Path

from app.tools import assess_command, assess_file, bash_paths, resolve_path

AUTO = [
    "ls", "ls -la", "pwd", "cat README.md", "head -n 20 app/server.py", "grep -rn TODO .", "find . -name '*.py'",
    "git status", "git log --oneline -5", "git diff", "git branch", "git branch -a", "git remote -v",
    "git config --get user.name", "python --version", "node -v", "pip list", "pip show httpx", "npm ls",
    "mkdir -p demo && cd demo && ls", "ls 2>&1 | head", "ls > /dev/null", "du -sh *", "echo hello", "wc -l *.py",
    "nvidia-smi", "ipconfig", "tasklist", "sed -n '1,20p' file.txt", "tree", "which python",
]
APPROVE = [
    "rm notes.txt", "rm -rf build", "del old.txt", "mv a.txt b.txt", "cp a b", "python hello.py", "python -c 'print(1)'",
    "node app.js", "pip install requests", "npm install", "git push", "git commit -m x", "git reset --hard",
    "git checkout main", "git branch -D old", "git config user.name bob", "curl https://example.com",
    "echo hi > out.txt", "echo hi >> out.txt", "ls &> out.txt", "cat .env", "cat ~/.ssh/id_rsa", "echo $API_KEY",
    "env", "printenv", "find . -name '*.tmp' -delete", "sed -i 's/a/b/' f.txt", "taskkill /F /IM notepad.exe",
    "shutdown /s", "chmod +x run.sh", "bash -c ls", "ls $(pwd)", "echo `whoami`", "winget install foo",
    "unknowncmd --flag", "ls | xargs rm",
]
BLOCK = ["rm -rf /", "rm -rf ~", "rm -fr /*", "rm -r -f /", "sudo rm -rf / --no-preserve-root", "format c:",
         "diskpart", "del /s /q c:\\*", ":(){ :|:& };:", "dd if=/dev/zero of=/dev/sda", "reg delete HKLM\\Software\\X"]


def test_commands():
    bad = []
    for cmd in AUTO:
        if (v := assess_command(cmd)).level != "auto":
            bad.append(f"expected auto:    {cmd!r} -> {v}")
    for cmd in APPROVE:
        if (v := assess_command(cmd)).level != "approve":
            bad.append(f"expected approve: {cmd!r} -> {v}")
    for cmd in BLOCK:
        if (v := assess_command(cmd)).level != "block":
            bad.append(f"expected block:   {cmd!r} -> {v}")
    assert not bad, "\n".join(bad)


def test_ask_every_command():
    assert assess_command("ls", ask_every_command=True).level == "approve"


def test_files(tmp_path: Path):
    ws = tmp_path.resolve()
    (ws / "exists.txt").write_text("x")
    assert assess_file("write_file", ws / "new.txt", ws, False).level == "auto"
    assert assess_file("write_file", ws / "exists.txt", ws, False).level == "approve"
    assert assess_file("write_file", ws.parent / "outside.txt", ws, False).level == "approve"
    assert assess_file("read_file", ws / ".env", ws, False).level == "approve"
    assert assess_file("read_file", ws / "notes.txt", ws, False).level == "auto"
    assert resolve_path("/c/Users", ws) == Path("C:/Users").resolve()
    assert resolve_path("sub/a.txt", ws) == ws / "sub" / "a.txt"
    # delete_file: always asks; never touches drive roots, home, system folders or a parent of the workspace
    assert assess_file("delete_file", ws / "exists.txt", ws, False).level == "approve"
    (ws / "sub").mkdir()
    assert "everything in it" in assess_file("delete_file", ws / "sub", ws, False).reason
    for target in (Path("C:/"), Path.home(), Path("C:/Windows"), Path("C:/Windows/System32"), Path("C:/Program Files"), ws.parent):
        assert assess_file("delete_file", target.resolve(), ws, False).level == "block", target


def test_bash_paths():
    assert bash_paths(r"python C:\Users\me\work\hello.py") == "python C:/Users/me/work/hello.py"
    assert bash_paths(r"cd T:\DEV && ls") == "cd T:/DEV && ls"
    assert bash_paths(r"printf 'a\nb'") == r"printf 'a\nb'"  # escapes that aren't drive paths are left alone


if __name__ == "__main__":
    import tempfile
    test_commands()
    test_ask_every_command()
    test_bash_paths()
    with tempfile.TemporaryDirectory() as d:
        test_files(Path(d))
    print("policy tests passed")
