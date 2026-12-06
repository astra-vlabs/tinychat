"""User settings that survive restarts (agent options), in data/settings.json. The webcam is chosen in the
browser, which owns it."""
import json
import threading
from pathlib import Path

from . import config


class Settings:
    def __init__(self, path: Path = config.DATA / "settings.json"):
        self.path = path
        self._lock = threading.Lock()
        self.data = {"agent": {"workspace": str(config.WORKSPACE), "ask_every_command": False}}
        if path.exists():
            saved = json.loads(path.read_text(encoding="utf-8"))
            self.data["agent"].update(saved.get("agent", {}))

    def _save(self):
        data = {**self.data, "agent": dict(self.agent)}
        if Path(self.agent["workspace"]) == config.WORKSPACE:
            del data["agent"]["workspace"]  # the default follows the app folder if it's moved
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        tmp.replace(self.path)

    def create_if_missing(self):
        """First run: write the default settings so there's a file to edit and back up."""
        with self._lock:
            if not self.path.exists():
                self._save()

    # ---- agent ---------------------------------------------------------------------------------
    @property
    def agent(self) -> dict:
        return self.data["agent"]

    @property
    def workspace(self) -> Path:
        return Path(self.agent["workspace"])

    def update_agent(self, workspace: str | None = None, ask_every_command: bool | None = None) -> dict:
        with self._lock:
            if workspace is not None:
                path = Path(workspace.strip()).expanduser()
                if not path.is_absolute():
                    raise ValueError("Use a full folder path, e.g. T:\\DEV\\my-project")
                path.mkdir(parents=True, exist_ok=True)
                self.agent["workspace"] = str(path.resolve())
            if ask_every_command is not None:
                self.agent["ask_every_command"] = bool(ask_every_command)
            self._save()
            return dict(self.agent)
