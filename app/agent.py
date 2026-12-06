"""Autonomous agent loop: the LLM plans, calls tools, reads each result and continues until it can
answer (or gives up after AGENT_MAX_STEPS). Everything streams to the browser as NDJSON events:

  delta            {text}                       answer text as it is generated
  note             {text}                       text the model said before calling tools (moved into the timeline)
  tool_start       {id, name, args, title}
  approval         {id, approval_id, reason}    paused until POST /api/agent/approve
  approval_result  {id, approved}
  tool_output      {id, text}                   live terminal / file output
  webcam_request   {id, request_id}             the page takes a webcam photo and POSTs it to /api/agent/frame
  tool_image       {id, image, label, width, height}
  tool_end         {id, status, summary, duration, exit_code?}   status: ok|error|denied|blocked
  retract          {text}                       the answer so far failed a self-check; the agent keeps working
  messages         {messages}                   this turn's assistant/tool messages, for the client's history
"""
import ast
import asyncio
import json
import platform
import re
import time
import uuid
from datetime import datetime

from . import config, tools


class Pending:
    """Requests waiting on the browser: approvals (POST /api/agent/approve) and webcam photos (/api/agent/frame)."""

    def __init__(self):
        self._pending: dict[str, asyncio.Future] = {}

    def open(self) -> tuple[str, asyncio.Future]:
        request_id = uuid.uuid4().hex[:12]
        fut = asyncio.get_running_loop().create_future()
        self._pending[request_id] = fut
        return request_id, fut

    def resolve(self, request_id: str, value) -> bool:
        fut = self._pending.pop(request_id, None)
        if fut is None or fut.done():
            return False
        fut.set_result(value)
        return True

    def discard(self, request_id: str):
        self._pending.pop(request_id, None)


def system_prompt(settings) -> str:
    # Keep this stable (no clock time) so llama.cpp can reuse its cached prompt.
    return (
        f"You are Shamwari (Shona for 'friend'), a warm, helpful assistant running entirely on the user's "
        f"{platform.system()} computer. You can act on it with tools: run {tools.SHELL_NAME} commands, list, read and "
        f"write files, and see through the user's webcam.\n"
        # The workspace's absolute path is deliberately left out: copying a long path, the model sometimes drops a
        # folder ("C:/Apps/Shamwari/hello.py" for ".../Shamwari/workspace/hello.py"). Relative paths can't go wrong.
        f"Workspace: the current folder for commands and relative paths, named '{settings.workspace.name}'. Use "
        f"relative paths for files in it. When the user asks where it is, call run_command(command='{PWD()}') and "
        f"give them the full path it prints.\n"
        f"Today: {datetime.now():%A %d %B %Y}\n\n"
        "How to work:\n"
        "- Use tools only when the request needs them. For normal conversation, just answer.\n"
        "- Do the real work with tools: to create or change a file, call write_file; to run a program or script, call "
        "run_command; to delete a file or folder, call delete_file; to move or rename, use run_command (mv); "
        "give file paths relative to the workspace (like hello.py), and write any absolute path with "
        "forward slashes (C:/Users/...); to see the user or anything in front of the webcam, call "
        "look_at_webcam.\n"
        "- Do every step the user asked for, one at a time: call a tool, check its result (exit code, errors), then "
        "decide the next step. If a step fails, try to fix it; if you can't, explain why.\n"
        "- Never say you created, ran, read or saw something unless a tool result above shows it.\n"
        "- Example: for 'make hello.py that prints hi and run it', first call write_file(path='hello.py', "
        "content='print(\"hi\")'), then run_command(command='python hello.py'), then report the output.\n"
        "- Never ask for permission in chat: just call the tool. For risky actions (deleting, overwriting, installing, "
        "running programs, network) the app itself shows the user an Allow/Deny button. If they deny one, don't try "
        "it again; suggest an alternative.\n"
        "- When the task is done, reply with a short summary of what you did and what you found.\n"
        "- Keep answers concise. If the user shares an image you get a description of it from a vision model."
    )


CLAIM = re.compile(r"\b(created|wrote|written|saved|generated|added|updated)\b", re.I)
FILENAME = re.compile(r"[\w\-./\\:]+\.(py|js|ts|jsx|tsx|html|css|json|txt|md|csv|sh|bat|ps1|ya?ml|toml|ini|cfg|xml|"
                      r"java|c|cpp|h|go|rs|rb|php|sql)\b", re.I)


def unverified_files(answer: str, workspace, turn: list[dict]) -> list[str]:
    """Files the answer claims were created/saved that don't exist: small models sometimes say they did work they skipped."""
    if not CLAIM.search(answer):
        return []
    written = set()
    for m in turn:
        for tc in m.get("tool_calls") or []:
            if tc["function"]["name"] == "write_file":
                try:
                    written.add(tools.resolve_path(json.loads(tc["function"]["arguments"]).get("path", ""), workspace).name.lower())
                except (ValueError, AttributeError):
                    pass
    missing = []
    for m in FILENAME.finditer(answer):
        name = m.group(0).strip("`'\".,")
        path = tools.resolve_path(name, workspace)
        if name not in missing and not path.exists() and path.name.lower() not in written:
            missing.append(name)
    return missing


REFUSAL = re.compile(r"\b(don'?t|do not|can'?t|cannot|unable to|not able to|no way to)\b[^.]{0,40}\b(access|see|view|"
                     r"connect|check|run|execute|open|look|perform|describe)", re.I)


ACTIONS = [  # (what the user asked for, tools that count as doing it, how to describe it)
    (r"\b(run|execute|launch|install)\b", {"run_command"}, "run it"),
    (r"\b(create|write|make|save|generate)\b[^.?!]*\b(\w+\.\w{1,5}|file|script)\b", {"write_file", "run_command"}, "create the file"),
    (r"\b(delete|remove|erase)\b", {"delete_file", "run_command"}, "delete it"),
    (r"\b(list|show)\b[^.?!]*\b(files|folder|workspace|directory|contents)\b", {"list_directory", "run_command"}, "list the files"),
]


PLACEHOLDER = re.compile(r"\[[^\]]{0,60}\b(description|insert|placeholder|output|result|details?|response|answer)\b"
                         r"[^\]]{0,60}\](?!\()", re.I)  # "[description of ...]", but not markdown links
CONFIRM = re.compile(r"\b(please confirm|confirm (if|that|whether)|do you want me to|would you like me to|shall i|"
                     r"should i (go ahead|proceed))\b|请确认|确认后|是否继续", re.I)
CJK = re.compile(r"[぀-ヿ㐀-䶿一-鿿가-힯]")  # Qwen sometimes drifts into Chinese


def is_instruction(text: str) -> bool:
    """'Delete x' / 'Can you run the tests?' are instructions; 'How do I run a script?' is a question."""
    if re.match(r"\s*(please\b|(can|could|would|will) you\b)", text, re.I):
        return True
    return not text.rstrip().endswith("?") and not re.match(
        r"\s*(how|what|why|when|where|which|who|is|are|do|does|did|should)\b", text, re.I)
DONE_CLAIM = re.compile(r"\b(has|have) been\b|\b(successfully|deleted|removed|executed|installed|overwritten|ran)\b", re.I)
NEGATION = re.compile(r"\b(not|didn'?t|did not|won'?t|wasn'?t|couldn'?t|declined|denied|cancell?ed|blocked|instead)\b", re.I)


def honest_about_declines(answer: str, declined: list[tuple[str, str, str]], others_succeeded: bool) -> str | None:
    """If the user said no (or the policy blocked it) but the answer claims it happened, return a truthful answer.
    Checked per sentence: "X has been deleted. You denied it, so it wasn't done." still contains a false claim."""
    sentences = re.split(r"(?<=[.!?])\s+|\n+", answer)
    if not declined or not any(DONE_CLAIM.search(s) and not NEGATION.search(s) for s in sentences):
        return None
    parts = "; ".join(f"{title.lower()} `{detail}`" + (" (blocked for safety)" if status == "blocked" else " (you declined)")
                      for title, detail, status in declined)
    if others_succeeded:  # keep the true parts of the answer, but correct the record
        return f"{answer.rstrip()}\n\n**Not done:** {parts}."
    return f"Okay, I didn't do that. Not done: {parts}. Tell me if you'd like me to try something else."


def self_check(request: str, answer: str, workspace, turn: list[dict],
               tools_offered: bool = True) -> tuple[str, str, str | None] | None:
    """Evaluate a would-be final answer. If it falls short, returns (note for the user, correction for the model,
    footnote to append if the model still hasn't fixed it after its retries)."""
    if CJK.search(answer) and not CJK.search(request):
        return ("the reply drifted into another language. Trying again.",
                "Reply in English, the language the user wrote in.", None)
    if not tools_offered:  # plain conversation: the tool-related checks don't apply
        return None
    if PLACEHOLDER.search(answer):
        return ("the answer had a placeholder instead of real results. Trying again.",
                "Your answer contained a placeholder like [description ...] instead of real results. Use your tools "
                "to get the real information, then answer with it.",
                "**Note:** I couldn't get the real information for this answer.")
    missing = unverified_files(answer, workspace, turn)
    if missing:
        names = ", ".join(missing)
        return (f"{names} doesn't exist yet. Going back to create it.",
                f"Check failed: you said you created {names}, but no such file exists. Call write_file to create it "
                f"now, then finish the task.",
                f"**Not done:** {names} wasn't actually created.")
    used = {tc["function"]["name"] for m in turn for tc in m.get("tool_calls") or []}
    wanted = [(need, label) for pattern, need, label in ACTIONS if re.search(pattern, request, re.I)]
    if used:  # already working on a task: did it do everything that was asked?
        todo = [label for need, label in wanted if not need & used]
        if todo:
            return (f"not finished yet, still need to {' and '.join(todo)}. Continuing.",
                    f"Not finished yet: the user also asked you to {' and '.join(todo)}. Do it now with your tools, "
                    f"then report what happened.",
                    f"**Not done:** I didn't {' or '.join(todo)}.")
    elif wanted and (CONFIRM.search(answer) or is_instruction(request)):  # asked to act, but nothing attempted
        return ("nothing was done yet (approvals happen in the app, not in chat). Continuing.",
                "Don't ask for confirmation in chat. Call the tool now: the app shows the user an Allow/Deny button "
                "for risky actions.",
                "**Not done yet:** nothing was changed. Ask again and I'll do it, with an Allow/Deny button for risky steps.")
    elif REFUSAL.search(answer):  # "I can't access ..." although a tool could do it
        return ("Shamwari can do this with its tools. Trying again.",
                "You do have access: use your tools (run_command, list_directory, read_file, write_file, delete_file, "
                "look_at_webcam) to do what the user asked. If it truly isn't possible, say why.", None)
    return None


def text_tool_calls(content: str) -> dict[int, dict]:
    """Small models sometimes write a tool call as text, e.g. `run_command(command='python x.py')` or a raw
    <tool_call>{...}</tool_call> block, instead of really calling it. Recover those (known tools, literal args only)."""
    names = {t["function"]["name"] for t in tools.TOOLS}
    found = []
    for m in re.finditer(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", content, re.S):
        try:
            obj = json.loads(m.group(1))
        except ValueError:
            continue
        if obj.get("name") in names and isinstance(obj.get("arguments", {}), dict):
            found.append((obj["name"], obj.get("arguments", {})))
    for m in re.finditer(r"\b(" + "|".join(names) + r")\((.*?)\)(?=[\s`).,;]|$)", content, re.S):
        try:
            call = ast.parse(m.group(0), mode="eval").body
            if call.args or not isinstance(call, ast.Call):
                continue
            found.append((m.group(1), {k.arg: ast.literal_eval(k.value) for k in call.keywords}))
        except (SyntaxError, ValueError):
            continue
    return {i: {"id": f"call_{uuid.uuid4().hex[:8]}", "name": n, "arguments": json.dumps(a)} for i, (n, a) in enumerate(found)}


WEBCAM_WORDS = re.compile(r"\b(web ?cams?|cameras?|cams?|see|seeing|look|looking|watch|holding|wearing|showing|face|"
                          r"smil(e|ing)|fingers?|selfie|room|behind me|in front of|visible|surroundings|around me|"
                          r"in view)\b", re.I)
COMPUTER_WORDS = re.compile(
    r"\b(files?|folders?|director(y|ies)|workspace|projects?|repo(sitory)?|git|commits?|branch(es)?|scripts?|code|"
    r"programs?|run|running|execute|launch|install(ed|ing)?|uninstall|delete|rename|compile|build|terminal|commands?|"
    r"shell|bash|powershell|cmd|python|pip|npm|node|version|disk|storage|ram|cpu|gpu|process(es)?|ip|network|wifi|"
    r"computer|pc|laptop|machine|desktop|downloads?|documents|paths?|logs?|tests?|server|ports?)\b"
    r"|\b[\w-]+\.(py|js|ts|json|md|txt|csv|html|css|ya?ml|toml|ini|cfg|log|sh|bat|ps1|java|cpp?|go|rs|rb|php|sql|xml)\b"
    r"|[\\/~]|\b[a-z]:", re.I)
WEBCAM_TOOLS = ("look_at_webcam",)
ATTACHED = "\n\n[Attached image"  # how the server marks a message that came with an image (see server.chat)


def tools_for(request: str, history: list[dict]) -> list[dict]:
    """Offer only the tools a message could plausibly need. A 1.5B model with tools in reach uses them for plain
    questions ("give me study tips" -> takes a webcam photo, or writes focus_tips.txt), so plain chat gets no tools."""
    recent = {tc["function"]["name"] for m in history[-8:] for tc in m.get("tool_calls") or []}
    webcam = bool(recent & set(WEBCAM_TOOLS)) or bool(WEBCAM_WORDS.search(request)) and ATTACHED not in request
    computer = bool(recent - set(WEBCAM_TOOLS)) or bool(COMPUTER_WORDS.search(request))
    return [t for t in tools.TOOLS if (webcam if t["function"]["name"] in WEBCAM_TOOLS else computer)]


def call_key(name: str, arguments: str) -> tuple[str, str]:
    try:
        return name, json.dumps(json.loads(arguments or "{}"), sort_keys=True)
    except ValueError:
        return name, arguments


def PWD() -> str:
    return "pwd -W" if tools.SHELL_NAME == "Git Bash" else "pwd"  # -W: C:/Users/... rather than /c/Users/...


def direct_calls(text: str, workspace) -> list[tuple[str, dict]]:
    """Unambiguous instructions ('delete notes.txt', 'run this command: ls -la', '$ git status', 'where is my
    workspace?') are carried out directly instead of hoping a 1.5B model picks the tool. Approval rules still apply."""
    if re.search(r"\b(where|full path|location)\b[^.!]*\b(workspace|my files|files (are |get )?saved|do you (save|put|keep))\b",
                 text, re.I):
        return [("run_command", {"command": PWD()})]
    m = re.match(r"\s*(?:please\s+)?(?:delete|remove)\s+(?:the\s+(?:file|folder)\s+)?[`'\"]?([\w./\\:-]*[\w/\\])[`'\"]?"
                 r"(?:\s+from\s+(?:the|my)\s+(?:workspace|folder|project))?\s*[.!]?\s*$", text, re.I)
    if m and tools.resolve_path(m.group(1), workspace).exists():
        return [("delete_file", {"path": m.group(1)})]
    m = re.match(r"\s*(?:please\s+)?(?:run|execute)\s+(?:this|the following|the)\s+command\s*[:\-]?\s*"
                 r"(?:`([^`]+)`.*?|[`'\"]?(.+?)[`'\"]?)\s*$|\s*\$\s+(.+)$", text, re.I | re.S)
    if m:  # `code` ends the command: "run the command `ls` and tell me what it shows"
        return [("run_command", {"command": next(g for g in m.groups() if g).strip()})]
    return []


CAM = r"\b(web ?cam|camera|cam)\b"
LOOK = re.compile(
    rf"\b(on|through|in|at|with|from|via|use|check|open|turn on|in front of) (my |the |your )?{CAM[2:]}"
    rf"|{CAM}[^.?!]{{0,40}}\b(see|sees|seeing|show|shows|showing|look|looks|view|anyone|anything|now)\b"
    r"|\b(can|could|do) you see\b|\bwhat (do|can) you see\b|\blook at (me|this|my|what)\b|\bsee me\b"
    r"|\bwhat (am i|i'?m) (holding|wearing|doing|showing|pointing at|eating|drinking)\b|\bhow do i look\b"
    r"|\bhow many fingers\b|\bwhat('?s| is) (in front of|behind) me\b"
    r"|\b(who('?s| is)|(is|are) (there )?(any|some)(one|body)) (here|with me|in the room|behind me|next to me|around)\b",
    re.I)
YES_NO = re.compile(r"\s*(is|are|am|do|does|did|can|could|was|were|has|have|will|would|should)\b", re.I)
NOT_WEBCAM = re.compile(r"\b(files?|folders?|code|script|output|errors?|logs?|screen(shot)?|text|message|page|website|"
                        r"terminal|image|picture|photo|diagram|chart)\b", re.I)


def wants_webcam(text: str) -> bool:
    """Whether the user asks to look through the webcam ('what can you see?', 'what am I holding?'). A 1.5B model
    often skips the tool and invents a scene (prompt hints and llama.cpp's tool_choice don't fix it reliably), so
    the agent takes the photo itself. 'Can you see the error in this code?' is not about the webcam."""
    if ATTACHED in text or not LOOK.search(text):
        return False
    return bool(re.search(CAM, text, re.I)) or not NOT_WEBCAM.search(text)


def tool_title(name: str, args: dict) -> tuple[str, str]:
    """Human label + argument summary for the UI."""
    return {
        "run_command": ("Run command", args.get("command", "")),
        "list_directory": ("List folder", args.get("path") or "."),
        "read_file": ("Read file", args.get("path", "")),
        "write_file": ("Write file", args.get("path", "")),
        "delete_file": ("Delete", args.get("path", "")),
        "look_at_webcam": ("Look through webcam", args.get("question", "")),
    }.get(name, (name, json.dumps(args)[:120]))


class Agent:
    def __init__(self, models, settings, approvals: Pending, frames: Pending):
        self.models, self.settings, self.approvals, self.frames = models, settings, approvals, frames

    async def warmup(self):
        """Process the agent's system prompt + tool definitions once so the first agent reply is fast
        (both tool sets: with and without the webcam tool)."""
        convo = [{"role": "system", "content": system_prompt(self.settings)}, {"role": "user", "content": "hi"}]
        for offered in (tools.TOOLS, tools_for("my files", []), None):
            async for _ in self.models.chat_deltas(convo, tools=offered, max_tokens=1):
                pass

    async def run(self, messages: list[dict]):
        ws = self.settings.workspace
        ws.mkdir(parents=True, exist_ok=True)
        turn: list[dict] = []  # this turn's messages in order; self-check corrections are marked "internal"
        corrections = 0
        declined: list[tuple[str, str, str]] = []  # (title, detail, status) of actions denied or blocked this turn
        started: dict[str, tuple[str, str]] = {}
        finished: set[tuple[str, str]] = set()  # calls that succeeded this turn
        succeeded = False
        request = messages[-1]["content"]
        offered = tools_for(request, messages)
        # Plain conversation gets the plain chat prompt: under the tool-centred agent prompt, with no tools on offer,
        # the model refuses things like "write a short story" ("I can't assist with that").
        convo = [{"role": "system", "content": system_prompt(self.settings) if offered else config.SYSTEM_PROMPT}, *messages]
        # Unambiguous requests are acted on directly on the first step (the model then reports the results).
        direct = [("look_at_webcam", {"question": request[:300]})] if wants_webcam(request) else direct_calls(request, ws)
        for step in range(config.AGENT_MAX_STEPS + 1):
            last = step == config.AGENT_MAX_STEPS
            extra = [{"role": "system", "content": "You have reached the step limit. Stop using tools and summarise "
                                                   "what you did, what worked and what is left."}] if last else []
            context = convo + [{k: v for k, v in m.items() if k != "internal"} for m in turn] + extra
            content, calls = "", {}
            if step == 0 and direct:
                calls = {i: {"id": f"call_{uuid.uuid4().hex[:8]}", "name": name, "arguments": json.dumps(args)}
                         for i, (name, args) in enumerate(direct)}
            else:
                async for delta in self.models.chat_deltas(context, tools=None if last else offered or None, temperature=0.2):
                    if delta.get("content"):
                        content += delta["content"]
                        yield {"type": "delta", "text": delta["content"]}
                    for tc in delta.get("tool_calls") or []:
                        slot = calls.setdefault(tc.get("index", 0), {"id": None, "name": "", "arguments": ""})
                        slot["id"] = tc.get("id") or slot["id"]
                        fn = tc.get("function") or {}
                        slot["name"] += fn.get("name") or ""
                        slot["arguments"] += fn.get("arguments") or ""
            if not calls and not last and offered:  # a tool call written out as text still counts, unless it already ran
                done = {call_key(tc["function"]["name"], tc["function"]["arguments"]) for m in turn for tc in m.get("tool_calls") or []}
                calls = {i: c for i, c in text_tool_calls(content).items() if call_key(c["name"], c["arguments"]) not in done}
            if not calls and not last and REFUSAL.search(content) and "look_at_webcam" in [t["function"]["name"] for t in offered] \
                    and not any(tc["function"]["name"] == "look_at_webcam" for m in turn for tc in m.get("tool_calls") or []):
                # "I can't see what's in front of the camera" although the webcam tool is right there (deep in a long
                # chat the model can refuse even after being corrected): take the photo instead of arguing.
                yield {"type": "retract", "text": "Self-check: I can look through the webcam for this. Looking now."}
                content, calls = "", {0: {"id": f"call_{uuid.uuid4().hex[:8]}", "name": "look_at_webcam",
                                          "arguments": json.dumps({"question": request[:300]})}}
            if not calls:
                # Evaluate the result before accepting it; send the model back (at most twice) if it fell short.
                problem = self_check(request, content, ws, turn, tools_offered=bool(offered))
                if problem and not last and corrections < 2:
                    corrections += 1
                    yield {"type": "retract", "text": f"Self-check: {problem[0]}"}
                    turn += [{"role": "assistant", "content": content, "internal": True},
                             {"role": "system", "content": problem[1], "internal": True}]
                    continue
                if problem and problem[2]:  # still short after the retries: at least don't let a false claim stand
                    note = f"\n\n{problem[2]}"
                    yield {"type": "delta", "text": note}
                    content += note
                honest = honest_about_declines(content, declined, succeeded)
                if honest:  # never let the answer claim something the user said no to
                    yield {"type": "retract", "text": "Self-check: that action was declined, so it didn't happen."}
                    yield {"type": "delta", "text": honest}
                    content = honest
                turn.append({"role": "assistant", "content": content})
                yield {"type": "messages", "messages": [m for m in turn if not m.get("internal")]}
                return
            if content.strip():
                yield {"type": "note", "text": content.strip()}
            ordered = [calls[i] for i in sorted(calls)]
            for c in ordered:
                c["id"] = c["id"] or f"call_{uuid.uuid4().hex[:8]}"
            turn.append({"role": "assistant", "content": content, "tool_calls": [
                {"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": c["arguments"] or "{}"}}
                for c in ordered]})
            for c in ordered:
                key = call_key(c["name"], c["arguments"])
                if key in finished:  # the model repeated a call that already succeeded: don't run it twice
                    turn.append({"role": "tool", "tool_call_id": c["id"], "content": "Already done above with this "
                                 "exact input; the result is unchanged. Don't repeat it. Give your final answer."})
                    continue
                result = "Error: the tool produced no result"
                async for ev in self.execute(c):
                    if ev["type"] == "_result":
                        result = ev["content"]
                        continue
                    if ev["type"] == "tool_start":
                        started[ev["id"]] = (ev["title"], ev["detail"])
                    elif ev["type"] == "tool_end" and ev["status"] in ("denied", "blocked"):
                        declined.append((*started.get(ev["id"], (c["name"], "")), ev["status"]))
                    elif ev["type"] == "tool_end" and ev["status"] == "ok":
                        succeeded = True
                        if c["name"] in ("write_file", "delete_file"):
                            finished.clear()  # files changed, so re-running a command (e.g. tests after a fix) is legitimate
                        else:
                            finished.add(key)
                    yield ev
                turn.append({"role": "tool", "tool_call_id": c["id"], "content": tools.clip_for_model(result)})

    # ---- one tool call -----------------------------------------------------------------------
    async def execute(self, call: dict):
        cid, name = call["id"], call["name"]
        try:
            args = json.loads(call["arguments"] or "{}")
            if not isinstance(args, dict):
                raise ValueError("arguments must be a JSON object")
        except ValueError as e:
            yield {"type": "tool_start", "id": cid, "name": name, "args": {}, "title": name, "detail": call["arguments"][:200]}
            yield {"type": "tool_end", "id": cid, "status": "error", "summary": "Invalid arguments", "duration": 0}
            yield {"type": "_result", "content": f"Error: invalid tool arguments ({e}). Send valid JSON."}
            return
        title, detail = tool_title(name, args)
        yield {"type": "tool_start", "id": cid, "name": name, "args": args, "title": title, "detail": detail}
        t0 = time.perf_counter()

        if name not in {t["function"]["name"] for t in tools.TOOLS}:
            yield self._end(cid, "error", f"Unknown tool {name}", t0)
            yield {"type": "_result", "content": f"Error: there is no tool called {name}."}
            return

        verdict = self.check(name, args)
        if verdict.level == "block":
            yield self._end(cid, "blocked", verdict.reason, t0)
            yield {"type": "_result", "content": f"Blocked for safety ({verdict.reason}). Do not try this again."}
            return
        if verdict.level == "approve":
            approval_id, fut = self.approvals.open()
            yield {"type": "approval", "id": cid, "approval_id": approval_id, "reason": verdict.reason}
            try:
                approved = await asyncio.wait_for(fut, config.APPROVAL_TIMEOUT)
            except asyncio.TimeoutError:
                approved = False
            finally:
                self.approvals.discard(approval_id)
            yield {"type": "approval_result", "id": cid, "approved": approved}
            if not approved:
                yield self._end(cid, "denied", "You denied this", t0)
                # Phrased so that even a small model repeating it verbatim reads naturally to the user.
                what = tool_title(name, args)
                yield {"type": "_result", "content": f"You declined this ({what[0].lower()}: {what[1]}), so I didn't do it."}
                return
            t0 = time.perf_counter()

        runner = getattr(self, f"_tool_{name}")
        async for ev in runner(cid, args, t0):
            yield ev

    def check(self, name: str, args: dict) -> tools.Verdict:
        ask_all = self.settings.agent.get("ask_every_command", False)
        if name == "run_command":
            return tools.assess_command(args.get("command", ""), ask_all)
        if name in ("read_file", "write_file", "list_directory", "delete_file"):
            path = tools.resolve_path(args.get("path", "."), self.settings.workspace)
            return tools.assess_file(name, path, self.settings.workspace, ask_all)
        return tools.Verdict("auto")

    @staticmethod
    def _end(cid, status, summary, t0, **extra):
        return {"type": "tool_end", "id": cid, "status": status, "summary": summary,
                "duration": round(time.perf_counter() - t0, 2), **extra}

    # ---- tools -------------------------------------------------------------------------------
    async def _tool_run_command(self, cid, args, t0):
        command = (args.get("command") or "").strip()
        if not command:
            yield self._end(cid, "error", "Empty command", t0)
            yield {"type": "_result", "content": "Error: the command was empty."}
            return
        output, shown, code, timed_out = [], 0, None, False
        async for ev in tools.run_command(command, self.settings.workspace):
            if ev[0] == "output":
                output.append(ev[1])
                if shown < tools.UI_OUTPUT_LIMIT:
                    shown += len(ev[1])
                    yield {"type": "tool_output", "id": cid, "text": ev[1]}
            else:
                _, code, timed_out = ev
        text = "".join(output).rstrip()
        note = f"timed out after {config.COMMAND_TIMEOUT}s and was stopped" if timed_out else f"exit code {code}"
        summary = "Timed out" if timed_out else ("Done" if code == 0 else f"Exit code {code}")
        yield self._end(cid, "ok" if code == 0 and not timed_out else "error", summary, t0, exit_code=code)
        yield {"type": "_result", "content": f"$ {command}\n{text or '(no output)'}\n[{note}]"}

    async def _file_tool(self, cid, t0, fn, *fn_args):
        try:
            text = await asyncio.to_thread(fn, *fn_args)
        except Exception as e:
            msg = str(e) or type(e).__name__
            yield {"type": "tool_output", "id": cid, "text": msg}
            yield self._end(cid, "error", msg[:120], t0)
            yield {"type": "_result", "content": f"Error: {msg}"}
            return
        yield {"type": "tool_output", "id": cid, "text": text}
        yield self._end(cid, "ok", "Done", t0)
        yield {"type": "_result", "content": text}

    async def _tool_list_directory(self, cid, args, t0):
        path = tools.resolve_path(args.get("path", "."), self.settings.workspace)
        async for ev in self._file_tool(cid, t0, tools.list_directory, path):
            yield ev

    async def _tool_read_file(self, cid, args, t0):
        path = tools.resolve_path(args.get("path", ""), self.settings.workspace)
        async for ev in self._file_tool(cid, t0, tools.read_file, path):
            yield ev

    async def _tool_delete_file(self, cid, args, t0):
        path = tools.resolve_path(args.get("path", ""), self.settings.workspace)
        async for ev in self._file_tool(cid, t0, tools.delete_file, path):
            yield ev

    async def _tool_write_file(self, cid, args, t0):
        path = tools.resolve_path(args.get("path", ""), self.settings.workspace)
        content = args.get("content")
        if not isinstance(content, str):
            content = json.dumps(content, indent=2) if content is not None else ""
        async for ev in self._file_tool(cid, t0, tools.write_file, path, content):
            yield ev

    async def _tool_look_at_webcam(self, cid, args, t0):
        # The browser owns the webcam: ask the page for a photo and wait (the first time, the browser asks the
        # user for permission, which can take a while).
        request_id, fut = self.frames.open()
        yield {"type": "webcam_request", "id": cid, "request_id": request_id}
        yield {"type": "tool_output", "id": cid, "text": "Taking a photo with the webcam…"}
        try:
            frame = await asyncio.wait_for(fut, config.WEBCAM_TIMEOUT)
        except asyncio.TimeoutError:
            frame = {"error": "the browser didn't send a photo in time (is the Shamwari page still open?)"}
        finally:
            self.frames.discard(request_id)
        try:
            if frame.get("error"):
                raise ValueError(frame["error"])
            tools.check_frame(frame.get("image"))
        except ValueError as e:
            yield {"type": "tool_output", "id": cid, "text": f"\n{e}"}
            yield self._end(cid, "error", "Webcam unavailable", t0)
            yield {"type": "_result", "content": f"Couldn't get a photo from the webcam: {e}. Tell the user what went "
                                                 "wrong; don't describe a scene."}
            return
        label = re.sub(r"\s*\([0-9a-f]{4}:[0-9a-f]{4}\)$", "", frame.get("label") or "") or "Webcam"  # drop USB ids
        width, height = frame.get("width"), frame.get("height")
        yield {"type": "tool_image", "id": cid, "image": frame["image"], "label": label, "width": width, "height": height}
        asked = (args.get("question") or "").strip()
        # SmolVLM answers yes/no questions with a bare "Yes." far too often; its plain description is reliable.
        question = "" if YES_NO.match(asked) else asked
        try:
            description = await self.models.describe_image(
                frame["image"], question, intro="This is a photo the user's webcam took just now.")
        except Exception as e:
            yield self._end(cid, "error", "Vision model failed", t0)
            yield {"type": "_result", "content": f"Got a webcam photo but the vision model failed: {e}"}
            return
        yield {"type": "tool_output", "id": cid, "text": description}
        yield self._end(cid, "ok", "Seen", t0)
        size = f"{width}x{height}" if width else "unknown size"
        reply = (f"Reply to '{asked}' in one or two short sentences: answer that question first, then say briefly "
                 "what you do see. Speak as yourself looking through the webcam ('I can see'), not about 'the "
                 "image'.") if asked else "Say briefly what you can see through the webcam ('I can see ...')."
        yield {"type": "_result", "content": f"Webcam photo taken just now ({size}). What the vision model sees: "
                                             f"{description}\n{reply}"}
