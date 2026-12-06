"""Agent self-check tests. Run: .venv\\Scripts\\python -m tests.test_self_check"""
import json
import tempfile
from pathlib import Path

from app.agent import direct_calls, honest_about_declines, self_check, text_tool_calls, tools_for, wants_webcam


def calls(*names_args):
    return [{"role": "assistant", "content": "", "tool_calls": [
        {"function": {"name": n, "arguments": json.dumps(a)}} for n, a in names_args]}]


def test_self_check(ws: Path):
    (ws / "real.py").write_text("print(1)")
    # claimed a file that doesn't exist
    assert "hello.py" in self_check("make hello.py", "I created hello.py for you.", ws, [])[0]
    # wrote the file but never ran it although asked
    turn = calls(("write_file", {"path": "real.py"}))
    assert "run it" in self_check("Create real.py and run it", "Created real.py.", ws, turn)[0]
    # did everything asked
    turn = calls(("write_file", {"path": "real.py"}), ("run_command", {"command": "python real.py"}))
    assert self_check("Create real.py and run it", "Done, it printed 1.", ws, turn) is None
    # denied actions still count as attempted
    assert self_check("delete real.py", "You declined, so I didn't delete it.", ws, calls(("delete_file", {"path": "real.py"}))) is None
    # refusing without trying a tool
    assert "tools" in self_check("what's on my webcam?", "I'm sorry, I don't have access to cameras.", ws, [])[0]
    # plain conversation and how-to questions pass
    assert self_check("tell me a joke", "Why did the chicken cross the road?", ws, []) is None
    assert self_check("how do I run a python script?", "Type python script.py in a terminal.", ws, []) is None
    assert self_check("are you there?", "I'm here and ready to help!", ws, []) is None
    # asking for permission in chat instead of calling the tool (the app handles approval)
    assert "nothing was done yet" in self_check("Delete count.py", "Sure. Please confirm if you want to proceed.", ws, [])[0]
    assert self_check("tell me a joke", "Would you like me to tell another?", ws, []) is None  # not an action request
    # an instruction with no tool attempted (even without asking for confirmation) is sent back
    assert "nothing was done yet" in self_check("Delete count.py", "Yes, I am sure. Please proceed with deleting count.py.", ws, [])[0]
    assert "nothing was done yet" in self_check("Can you run the tests?", "Sure thing!", ws, [])[0]
    assert "placeholder" in self_check("Delete count.py", "I will delete it.\n[user's response]", ws, [])[0]
    assert self_check("hi", "See [the output guide](https://example.com).", ws, []) is None  # markdown link is fine
    # drifting into Chinese (Qwen does this), including asking for confirmation in Chinese
    assert "language" in self_check("Delete count.py", "ToDelete count.py，请确认。确认后继续。", ws, [])[0]
    assert self_check("你好", "你好！有什么可以帮你？", ws, []) is None  # the user wrote in Chinese: fine
    # footnotes used when the model still hasn't fixed things after its retries
    turn = calls(("write_file", {"path": "real.py"}))
    assert self_check("Create real.py and run it", "It has been run successfully.", ws, turn)[2] == "**Not done:** I didn't run it."
    # placeholder instead of real results
    assert "placeholder" in self_check("what's on the camera?", "Here is what I see: [description of the scene].", ws, [])[0]


def test_declines():
    denied = [("Delete", "count.py", "denied")]
    # claims the denied deletion happened -> replaced with the truth
    fixed = honest_about_declines("The Python script count.py has been deleted.", denied, False)
    assert fixed.startswith("Okay, I didn't do that") and "count.py" in fixed
    # honest answers are left alone
    assert honest_about_declines("I didn't delete count.py because you declined.", denied, False) is None
    assert honest_about_declines("Done!", [], False) is None
    # a false claim followed by the truth is still a false claim
    fixed = honest_about_declines("The Python script count.py has been deleted. The user denied the action, so it was not executed.", denied, False)
    assert fixed and fixed.startswith("Okay, I didn't do that")
    # mixed turn: keep the true part, append the correction
    mixed = honest_about_declines("I created a.py and deleted b.py successfully.", [("Delete", "b.py", "denied")], True)
    assert mixed.startswith("I created a.py") and "**Not done:** delete `b.py` (you declined)" in mixed


def test_text_tool_calls():
    got = text_tool_calls("Now, let's run the script. (run_command(command='python count.py'))")
    assert [(c["name"], json.loads(c["arguments"])) for c in got.values()] == [("run_command", {"command": "python count.py"})]
    got = text_tool_calls('<tool_call>\n{"name": "delete_file", "arguments": {"path": "a.txt"}}\n</tool_call>')
    assert [(c["name"], json.loads(c["arguments"])) for c in got.values()] == [("delete_file", {"path": "a.txt"})]
    assert text_tool_calls("I ran the script with python count.py and it worked.") == {}
    assert text_tool_calls("run_command(command=os.system('x'))") == {}  # only literal arguments, nothing is evaluated
    assert text_tool_calls("evil_tool(x='y')") == {}


def test_tools_for():
    names = lambda req, hist=(): [t["function"]["name"] for t in tools_for(req, list(hist))]
    for chat in ("Give me three quick tips for staying focused while studying.", "Write a haiku about rain",
                 "tell me a joke", "Explain how solar panels work", "What does Shamwari mean?"):
        assert names(chat) == [], chat                                     # plain conversation: no tools
    for task in ("What files are in my workspace?", "what python version is installed?", "Delete count.py",
                 "run the tests", "what is my IP address?", "how much disk space do I have left?", "show me notes.md"):
        assert "run_command" in names(task) and "look_at_webcam" not in names(task), task
    assert names("What can you see?") == ["look_at_webcam"]
    assert names("what am I holding?") == ["look_at_webcam"]
    assert names("what about now?", calls(("look_at_webcam", {}))) == ["look_at_webcam"]  # follow-up
    assert names("What do you see?\n\n[Attached image - vision model description: a cat]") == []  # uses the image
    assert "run_command" in names("and now run it", calls(("write_file", {"path": "a.py"})))


def test_direct_calls(ws: Path):
    (ws / "count.py").write_text("x")
    assert direct_calls("Delete count.py", ws) == [("delete_file", {"path": "count.py"})]
    assert direct_calls("Please delete `count.py` from the workspace.", ws) == [("delete_file", {"path": "count.py"})]
    assert direct_calls("Please delete count.py.", ws) == [("delete_file", {"path": "count.py"})]  # not "count.py."
    assert direct_calls("Run the command `bad-tool --check` and tell me what happened.", ws) == \
        [("run_command", {"command": "bad-tool --check"})]
    assert direct_calls('Run this command: "python x.py"', ws) == [("run_command", {"command": "python x.py"})]
    assert direct_calls("Delete missing.py", ws) == []                       # doesn't exist: let the model handle it
    assert direct_calls("delete the old logs and tidy up", ws) == []         # not unambiguous
    assert direct_calls("Run this command: sleep 30", ws) == [("run_command", {"command": "sleep 30"})]
    assert direct_calls("$ git status", ws) == [("run_command", {"command": "git status"})]
    assert direct_calls("How do I run a command in bash?", ws) == []
    for where in ("Where is my workspace folder?", "where are my files saved?", "What's the full path of the workspace?",
                  "Where do you save files?"):
        assert [c[0] for c in direct_calls(where, ws)] == ["run_command"], where
        assert direct_calls(where, ws)[0][1]["command"] in ("pwd", "pwd -W")
    assert direct_calls("What files are in my workspace?", ws) == []        # listing is the model's job


def test_wants_webcam():
    for look in ("What can you see?", "Can you see me?", "What am I holding?", "what's on my webcam right now?",
                 "Look at me and tell me if my shirt is ironed", "How many fingers am I holding up?", "how do I look?",
                 "Check the camera", "what does the camera see?", "Is anyone behind me? Use the webcam.",
                 "What's in front of me?", "can you see what I'm showing you", "Is anyone behind me?",
                 "is there someone in the room?", "Who is next to me?", "How many cats are in front of the camera?"):
        assert wants_webcam(look), look
    for other in ("tell me a joke", "What camera should I buy for vlogging?", "How do I use a webcam in Python?",
                  "Can you see the error in this code?", "what do you see in the log output?", "Delete count.py",
                  "Look at notes.md and summarise it", "What can you see?\n\n[Attached image - vision model description: x]"):
        assert not wants_webcam(other), other


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        test_self_check(Path(d))
        test_direct_calls(Path(d))
    test_wants_webcam()
    test_text_tool_calls()
    test_tools_for()
    test_declines()
    print("self-check tests passed")
