"""Command runner tests for both shells, plus settings storage. Run: .venv\\Scripts\\python -m tests.test_shell"""
import asyncio
import json
import tempfile
from pathlib import Path

from app import config, tools
from app.settings import Settings


async def run(command: str, cwd: Path) -> tuple[str, int]:
    out, code = "", None
    async for ev in tools.run_command(command, cwd, timeout=60):
        if ev[0] == "output":
            out += ev[1]
        else:
            code = ev[1]
    return out, code


def test_powershell(ws: Path):
    tools.SHELL_NAME, tools.SHELL_ARGV = "PowerShell", ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command"]
    (ws / "helper.py").write_text("X = 42\n")
    (ws / "hello.py").write_text("import sys, helper\nprint('hi', helper.X)\nprint('warn', file=sys.stderr)\n")
    out, code = asyncio.run(run("python hello.py", ws))
    assert code == 0 and "hi 42" in out and "warn" in out, (code, out)
    # a failing cmdlet is a failure (PowerShell itself would exit 0), shown as its plain message
    out, code = asyncio.run(run("Get-Content missing.txt", ws))
    assert code == 1 and "missing.txt" in out and "CategoryInfo" not in out, (code, out)
    out, code = asyncio.run(run("python -c \"import sys; sys.exit(3)\"", ws))
    assert code == 3, (code, out)
    out, code = asyncio.run(run("ls; echo done", ws))
    assert code == 0 and "hello.py" in out and "done" in out, (code, out)


def test_bash(ws: Path):
    name, argv = tools.find_shell()
    if name != "Git Bash":
        print("  (Git Bash not installed: skipped)")
        return
    tools.SHELL_NAME, tools.SHELL_ARGV = name, argv
    out, code = asyncio.run(run("python hello.py && ls", ws))
    assert code == 0 and "hi 42" in out and "helper.py" in out, (code, out)
    out, code = asyncio.run(run("cat missing.txt", ws))
    assert code != 0 and "missing.txt" in out, (code, out)


def test_settings(d: Path):
    path = d / "settings.json"
    s = Settings(path)
    s.create_if_missing()
    saved = json.loads(path.read_text())
    assert saved == {"agent": {"ask_every_command": False}}  # the default workspace isn't pinned
    s.update_agent(ask_every_command=True)
    assert "workspace" not in json.loads(path.read_text())["agent"]
    s.update_agent(workspace=str(d / "proj"))
    assert json.loads(path.read_text())["agent"]["workspace"] == str((d / "proj").resolve())
    assert Settings(path).workspace == (d / "proj").resolve() and Settings(path).agent["ask_every_command"] is True
    s.update_agent(workspace=str(config.WORKSPACE))
    assert "workspace" not in json.loads(path.read_text())["agent"]


if __name__ == "__main__":
    shell = tools.SHELL_NAME, tools.SHELL_ARGV
    with tempfile.TemporaryDirectory() as d:
        test_powershell(Path(d))
        test_bash(Path(d))
    tools.SHELL_NAME, tools.SHELL_ARGV = shell
    with tempfile.TemporaryDirectory() as d:
        test_settings(Path(d))
    print("shell + settings tests passed")
