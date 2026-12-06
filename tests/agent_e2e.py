"""End-to-end agent test against a running Shamwari server. It plays the browser's part, including sending
webcam photos (tests/assets/cats.jpg) when the agent asks for one.

Usage (from the project root, with the server running):
  .venv\\Scripts\\python -m tests.agent_e2e

Covers: settings, read-only tools, write + run a script with approval, denying an action, approving one,
webcam vision, a blocked webcam, plain chat in agent mode, follow-up using tool history, error recovery,
cancelling a running command, and chat with the agent switched off.
"""
import base64
import json
import os
import re
import subprocess
import sys
import time

import httpx

sys.stdout.reconfigure(errors="replace")  # model answers may contain characters the Windows console can't show
BASE =f"http://127.0.0.1:{os.getenv('SHAMWARI_PORT', 8000)}"
CATS = "data:image/jpeg;base64," + base64.b64encode(open(os.path.join(os.path.dirname(__file__), "assets", "cats.jpg"), "rb").read()).decode()
PHOTO = {"image": CATS, "width": 640, "height": 480, "label": "Test webcam (046d:0825)"}
client = httpx.Client(base_url=BASE, timeout=180)
failures = []


def check(cond, label):
    print(("  ok   " if cond else "  FAIL ") + label)
    if not cond:
        failures.append(label)


def chat(text, history=None, decide=lambda ev: True, agent=True, abort_after=None, webcam=PHOTO):
    """Send a message, auto-answer approvals with decide(event) and webcam requests with `webcam` (a photo, or
    {"error": ...}), return (events, answer, messages, tool ends)."""
    history = (history or []) + [{"role": "user", "content": text}]
    events, answer, messages = [], "", []
    started = time.time()
    with client.stream("POST", "/api/chat", json={"messages": history, "agent": agent}) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            ev = json.loads(line)
            events.append(ev)
            if ev["type"] == "delta":
                answer += ev["text"]
            elif ev["type"] in ("note", "retract"):  # text so far was a thought / failed the self-check (as in the UI)
                answer = ""
            elif ev["type"] == "approval":
                ok = decide(ev)
                client.post("/api/agent/approve", json={"approval_id": ev["approval_id"], "approved": ok}).raise_for_status()
            elif ev["type"] == "webcam_request":
                client.post("/api/agent/frame", json={"request_id": ev["request_id"], **webcam}).raise_for_status()
            elif ev["type"] == "messages":
                messages = ev["messages"]
            elif ev["type"] == "error":
                print("  server error:", ev["text"])
            if abort_after and abort_after(ev):
                break
    tools_used = [(e["name"], e.get("detail", "")) for e in events if e["type"] == "tool_start"]
    ends = {e["id"]: e for e in events if e["type"] == "tool_end"}
    print(f"  [{time.time() - started:.1f}s] tools={tools_used}")
    print(f"  answer: {answer.strip()[:220]!r}")
    return events, answer.strip(), history + messages, ends


def main():
    print("== settings")
    s = client.get("/api/settings").json()
    print("  shell:", s["agent"]["shell"], "| workspace:", s["agent"]["workspace"])
    ws = s["agent"]["workspace"]
    check(set(s) == {"agent"}, "settings hold agent options only")
    check(client.get("/api/cameras").status_code == 404, "IP camera endpoints are gone")
    r = client.post("/api/agent/frame", json={"request_id": "nope", **PHOTO})
    check(r.status_code == 404, "a photo nobody asked for is rejected")

    print("== read-only tool (no approval)")
    events, answer, _, ends = chat("What files are in my workspace?")
    check(any(e["type"] == "tool_start" for e in events), "used a tool")
    check(not any(e["type"] == "approval" for e in events), "no approval needed")
    check(all(e["status"] == "ok" for e in ends.values()) and answer, "tool succeeded and answered")

    print("== multi-step: write + run a script (approval for running it)")
    for leftover in ("hello.py",):
        p = os.path.join(ws, leftover)
        if os.path.exists(p):
            os.remove(p)
    events, answer, history, ends = chat("Create a python script hello.py that prints 'hello from shamwari', then run it and tell me the output.")
    names = [e["name"] for e in events if e["type"] == "tool_start"]
    check("write_file" in names and "run_command" in names, f"wrote and ran ({names})")
    check(os.path.exists(os.path.join(ws, "hello.py")), "hello.py exists on disk")
    check(any(e["type"] == "approval" for e in events), "running the script asked for approval")
    out = "".join(e["text"] for e in events if e["type"] == "tool_output")
    check("hello from shamwari" in out, "terminal output streamed back")
    check("hello from shamwari" in answer.lower(), "answer reports the output")

    print("== follow-up uses the tool history")
    _, answer, _, _ = chat("What exactly did that script print?", history=history)
    check("hello from shamwari" in answer.lower(), "remembers the earlier tool result")

    print("== deny a destructive action")
    events, answer, _, ends = chat("Delete hello.py from the workspace.", decide=lambda ev: False)
    check(any(e["type"] == "tool_start" and e["name"] == "delete_file" for e in events), "chose delete_file")
    check(any(e["type"] == "approval" for e in events), "asked before deleting")
    check(any(e["status"] == "denied" for e in ends.values()), "action marked denied")
    check(os.path.exists(os.path.join(ws, "hello.py")), "file still exists after denial")
    check(not re.search(r"(has been|was|successfully) deleted", answer, re.I), f"answer doesn't claim it was deleted ({answer[:80]!r})")

    print("== approve a deletion")
    with open(os.path.join(ws, "scratch.txt"), "w") as f:
        f.write("temporary")
    events, answer, _, ends = chat("Please delete scratch.txt.", decide=lambda ev: True)
    check(any(e["status"] == "ok" for e in ends.values()), "deletion ran after approval")
    check(not os.path.exists(os.path.join(ws, "scratch.txt")), "scratch.txt is gone")

    print("== webcam vision")
    events, answer, history, ends = chat("What can you see on my webcam right now?")
    imgs = [e for e in events if e["type"] == "tool_image"]
    check(any(e["type"] == "webcam_request" for e in events), "asked the browser for a webcam photo")
    check(bool(imgs) and imgs[0]["image"].startswith("data:image/jpeg") and imgs[0]["label"] == "Test webcam",
          f"photo shown in the chat, labelled {imgs[0]['label'] if imgs else None!r}")
    check(bool(ends) and all(e["status"] == "ok" for e in ends.values()), "webcam tool succeeded")
    check("cat" in answer.lower(), "described the cats in the photo")
    _, answer, _, _ = chat("What colour is the blanket?", history=history)
    check("pink" in answer.lower() or "red" in answer.lower(), "follow-up about the photo")

    print("== webcam blocked in the browser")
    events, answer, _, ends = chat("Can you see me?", webcam={"error": "Webcam access is blocked. Allow the camera for this page, then try again."})
    check(any(e["status"] == "error" for e in ends.values()), "webcam tool reported the error")
    check(not any(e["type"] == "tool_image" for e in events), "no photo shown")
    check(any(w in answer.lower() for w in ("block", "allow", "permission", "access", "couldn", "unable", "can't", "cannot")),
          "answer explains the webcam is blocked")
    check("cat" not in answer.lower(), "doesn't invent a scene")

    print("== plain chat in agent mode")
    events, answer, _, _ = chat("Tell me a short joke.")
    check(not any(e["type"] == "tool_start" for e in events) and answer, "answered without tools")
    for request in ("Write a short story about a dog.", "Write a short poem about a cat."):
        events, answer, _, _ = chat(request)
        check(not any(e["type"] == "tool_start" for e in events) and len(answer) > 80
              and not re.search(r"can'?t assist|cannot assist|unable to", answer, re.I), f"wrote it: {request}")

    print("== error recovery")
    events, answer, _, ends = chat("Run the command `definitely-not-a-real-tool --check` and tell me what happened.")
    check(any(e.get("exit_code") not in (0, None) for e in ends.values()), "command failed with a non-zero exit code")
    check(any(w in answer.lower() for w in ("not found", "not recognized", "doesn't exist", "does not exist", "not installed", "isn't", "error", "failed")), "answer explains the failure")

    print("== cancel a running command")
    before = _running("sleep 45")
    chat("Run this command: sleep 45", abort_after=lambda ev: ev["type"] == "tool_output" or (ev["type"] == "tool_start" and _later(1.5)))
    time.sleep(2)
    check(_running("sleep 45") <= before, "sleep process was killed after Stop")

    print("== agent switched off")
    events, answer, _, _ = chat("Say hello in Shona.", agent=False)
    check(answer and not any(e["type"] == "tool_start" for e in events), "plain chat still works")

    print("\nFAILURES:" if failures else "\nALL AGENT CHECKS PASSED", *failures, sep="\n  ")
    raise SystemExit(1 if failures else 0)


def _running(fragment):
    """Processes whose command line contains `fragment` (bash and sleep.exe, or powershell.exe), except this query."""
    query = f"(Get-CimInstance Win32_Process -Filter \"CommandLine LIKE '%{fragment}%'\" | Where-Object ProcessId -ne $PID).Count"
    out = subprocess.run(["powershell.exe", "-NoProfile", "-Command", query], capture_output=True, text=True).stdout
    return int(out.strip() or 0)


def _later(seconds):
    time.sleep(seconds)
    return True


if __name__ == "__main__":
    main()
