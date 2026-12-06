"""Tests for setup.py's platform logic (offline). Run:  python -m tests.test_setup   (add --online to HEAD-check every download URL)"""
import sys
import tempfile
import zipfile
from pathlib import Path

import setup as S

T = S.LLAMA_TAG
CASES = [  # (system, arch, build, vulkan_loader_present) -> expected files
    (("Windows", "x64", "auto", False), [f"llama-{T}-bin-win-vulkan-x64.zip"]),
    (("Windows", "x64", "cpu", False), [f"llama-{T}-bin-win-cpu-x64.zip"]),
    (("Windows", "x64", "cuda", False), [f"llama-{T}-bin-win-cuda-12.4-x64.zip", "cudart-llama-bin-win-cuda-12.4-x64.zip"]),
    (("Windows", "arm64", "auto", False), [f"llama-{T}-bin-win-vulkan-arm64.zip"]),
    (("Darwin", "arm64", "auto", False), [f"llama-{T}-bin-macos-arm64.tar.gz"]),
    (("Darwin", "x64", "auto", False), [f"llama-{T}-bin-macos-x64.tar.gz"]),
    (("Linux", "x64", "auto", False), [f"llama-{T}-bin-ubuntu-x64.tar.gz"]),
    (("Linux", "x64", "auto", True), [f"llama-{T}-bin-ubuntu-vulkan-x64.tar.gz"]),
    (("Linux", "x64", "cpu", True), [f"llama-{T}-bin-ubuntu-x64.tar.gz"]),
    (("Linux", "x64", "vulkan", False), [f"llama-{T}-bin-ubuntu-vulkan-x64.tar.gz"]),
    (("Linux", "arm64", "auto", False), [f"llama-{T}-bin-ubuntu-arm64.tar.gz"]),
    (("Linux", "arm64", "auto", True), [f"llama-{T}-bin-ubuntu-vulkan-arm64.tar.gz"]),
    (("Linux", "x64", "cuda", False), [f"llama-{T}-bin-ubuntu-cuda-12.8-x64.tar.gz", f"cudart-llama-{T}-bin-ubuntu-cuda-12.8-x64.tar.gz"]),
]


def test_assets():
    for args, expected in CASES:
        got = S.llama_assets(*args)
        assert got == expected, f"{args}: {got} != {expected}"
    for bad in (("Windows", "", "auto", False), ("Linux", "", "auto", False), ("FreeBSD", "x64", "auto", False)):
        try:
            S.llama_assets(*bad)
        except RuntimeError:
            continue
        raise AssertionError(f"{bad} should be rejected")


def test_safe_extract_blocks_traversal():
    with tempfile.TemporaryDirectory() as d:
        evil = Path(d) / "evil.zip"
        with zipfile.ZipFile(evil, "w") as z:
            z.writestr("../escape.txt", "x")
        try:
            S.safe_extract(evil, Path(d) / "out")
        except RuntimeError as e:
            assert "unsafe" in str(e)
        else:
            raise AssertionError("path traversal was not blocked")
        assert not (Path(d) / "escape.txt").exists()


def test_torch_support_table():
    S.SYSTEM, S.ARCH = "Darwin", "x64"
    assert S.torch_supported() is not None          # Intel Macs: no PyTorch 2.8 wheels -> speech helper skipped, English works
    S.SYSTEM, S.ARCH = "Darwin", "arm64"
    assert S.torch_supported() is None
    S.SYSTEM, S.ARCH = "Linux", "x64"
    assert S.torch_supported() is None


def online():
    import urllib.request
    urls = {f"https://github.com/ggml-org/llama.cpp/releases/download/{T}/{n}" for args, exp in CASES if args[0] != "Linux" or True for n in exp}
    bad = []
    for u in sorted(urls):
        try:
            urllib.request.urlopen(urllib.request.Request(u, method="HEAD", headers={"User-Agent": "shamwari-setup"}), timeout=30)
            print("  exists ", u.rsplit("/", 1)[1])
        except Exception as e:
            bad.append(u)
            print("  MISSING", u.rsplit("/", 1)[1], e)
    assert not bad, f"{len(bad)} download(s) missing"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
    if "--online" in sys.argv:
        online()
        print("ok  every download URL exists")
