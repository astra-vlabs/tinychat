"""Webcam photo handling (the browser takes the photo; the server checks it and hands it to the agent).
Run: .venv\\Scripts\\python -m tests.test_webcam"""
import asyncio
import base64
from pathlib import Path

from app import tools
from app.agent import Pending

CATS = Path(__file__).parent / "assets" / "cats.jpg"


def test_check_frame():
    jpeg = CATS.read_bytes()
    assert tools.check_frame("data:image/jpeg;base64," + base64.b64encode(jpeg).decode()) == jpeg
    for bad, why in (("", "JPEG, PNG or WebP"), ("data:text/html;base64,PGI+", "JPEG, PNG or WebP"),
                     ("data:image/jpeg;base64,not base64!", "corrupted"),
                     ("data:image/jpeg;base64," + base64.b64encode(b"GIF89a...").decode(), "corrupted"),
                     ("data:image/jpeg;base64," + base64.b64encode(b"\xff\xd8" + bytes(9_000_000)).decode(), "too large")):
        try:
            tools.check_frame(bad)
        except ValueError as e:
            assert why in str(e), (why, e)
        else:
            raise AssertionError(f"accepted {bad[:40]!r}")


def test_pending():
    async def run():
        frames = Pending()
        request_id, fut = frames.open()
        assert frames.resolve(request_id, {"error": "blocked"}) and (await fut) == {"error": "blocked"}
        assert not frames.resolve(request_id, {})          # answered once only
        assert not frames.resolve("nope", {})              # unknown or expired
    asyncio.run(run())


if __name__ == "__main__":
    test_check_frame()
    test_pending()
    print("webcam tests passed")
