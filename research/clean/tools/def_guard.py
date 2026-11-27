"""Definitions guard (Shonu, 2026-11-27): "we need to have a guard for definition changing ... whenever we want to
think of another one it's an explicit change which we need to approve".

research/clean/DEFINITIONS.md holds every research name and definition. This script is wired as four hooks:

  pre     PreToolUse  (Edit|Write|MultiEdit|NotebookEdit|Bash)
          - blocks an edit of DEFINITIONS.md unless research/clean/.def-ok exists (Shonu creates it: `! touch ...`)
          - always blocks a Bash command that creates .def-ok (no self-grant) or writes DEFINITIONS.md through the shell
  post    PostToolUse (Edit|Write|MultiEdit)
          - after an edit of DEFINITIONS.md: deletes .def-ok (one yes = one change), checks the change log rows
  prompt  UserPromptSubmit
          - on a research prompt: prints the names, definitions and object tables into context
  stop    Stop
          - blocks the stop ONCE if the last reply (outside code) uses a retired label, or renames a locked term
            without a DEFINITION CHANGE REQUEST block

Exit 2 + stderr = shown to Claude and the tool call is blocked (pre) or flagged (post).
"""
import json
import os
import re
import sys

CLEAN = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFS = os.path.join(CLEAN, "DEFINITIONS.md")
TOKEN = os.path.join(CLEAN, ".def-ok")

RESEARCH = re.compile(r"\b(neurons?|tree|parents?|child(ren)?|siblings?|coarse|reads?|writes?|vecread|branch|cut|"
                      r"session|distill|layer\d?|channel|object|essay|theory|network)\b", re.I)
RETIRED = re.compile(r"(?<![\w/.-])(X|Z|P90|P95|Y139|R86|R219|W50P|W50R|W95|W5|v2)(?![\w/.-])")
RENAME = re.compile(r"not (?:the|a) (?:parent|child|sibling|coarse neuron)|wrong name|bad name|loose name|"
                    r"let'?s call|I'?ll call|should be called|new (?:name|definition|term)\b|\brenam(?:e|ed|ing)\b", re.I)
REQUEST = "DEFINITION CHANGE REQUEST"
WRITE_OPS = re.compile(r"(>|\btee\b|sed\s+-i|perl\s+-i|\bmv\b|\bcp\b|\brm\b|\btruncate\b|\bln\b|\binstall\b|"
                       r"open\(|write_text|\bed\b)")


def block(msg):
    sys.stderr.write("[definitions guard] " + msg + "\n")
    sys.exit(2)


def is_defs(path):
    if not path:
        return False
    try:
        return os.path.realpath(path) == os.path.realpath(DEFS)
    except OSError:
        return False


def pre(ev):
    tool, ti = ev.get("tool_name", ""), ev.get("tool_input", {}) or {}
    if tool == "Bash":
        cmd = ti.get("command", "")
        if ".def-ok" in cmd and WRITE_OPS.search(cmd) or re.search(r"\btouch\b[^;&|]*\.def-ok", cmd):
            block("Only Shonu creates research/clean/.def-ok (he types `! touch research/clean/.def-ok`). "
                  "Ask with a DEFINITION CHANGE REQUEST block.")
        if "DEFINITIONS.md" in cmd and WRITE_OPS.search(cmd):
            block("Do not change DEFINITIONS.md through the shell. Use Edit after Shonu's yes.")
        return
    path = ti.get("file_path") or ti.get("notebook_path")
    if path and os.path.basename(path) == ".def-ok":
        block("Only Shonu creates research/clean/.def-ok. Ask with a DEFINITION CHANGE REQUEST block.")
    if is_defs(path) and not os.path.exists(TOKEN):
        block("DEFINITIONS.md is locked. Write a DEFINITION CHANGE REQUEST (term, now, proposed, why) and wait for "
              "Shonu's yes. He unlocks one edit with `! touch research/clean/.def-ok`.")


def post(ev):
    ti = ev.get("tool_input", {}) or {}
    if not is_defs(ti.get("file_path")):
        return
    if os.path.exists(TOKEN):
        os.remove(TOKEN)
    text = open(DEFS).read()
    log = text.split("## Change log", 1)
    bad = []
    if len(log) == 2:
        for ln in log[1].splitlines():
            if ln.startswith("|") and not re.match(r"^\|[\s:|-]+\|$", ln) and "Shonu's words" not in ln \
                    and "Shonu:" not in ln:
                bad.append(ln.strip())
    else:
        bad.append("(no '## Change log' section)")
    if bad:
        block("DEFINITIONS.md edited (unlock used up). Each change-log row needs Shonu's words as 'Shonu: \"...\"'. "
              "Fix: " + " | ".join(bad))


def section(text, title):
    m = re.search(r"^## " + re.escape(title) + r".*?$(.*?)(?=^## |\Z)", text, re.M | re.S)
    return m.group(1).strip() if m else ""


def prompt(ev):
    if not RESEARCH.search(ev.get("prompt", "") or "") or not os.path.exists(DEFS):
        return
    t = open(DEFS).read()
    print("[LOCKED names and definitions: research/clean/DEFINITIONS.md. Use only these. A new name or meaning = "
          "a DEFINITION CHANGE REQUEST block, then wait for Shonu's yes. Retired letter labels never appear in "
          "prose.]")
    for s in ("Networks", "Definitions", "The object (neuron study)", "Retired labels"):
        print("\n## " + s + "\n" + section(t, s))


def last_reply(path):
    texts = []
    try:
        lines = open(path).read().splitlines()
    except OSError:
        return ""
    for line in lines:
        try:
            o = json.loads(line)
        except ValueError:
            continue
        c = (o.get("message") or {}).get("content")
        if o.get("type") == "user":
            real = isinstance(c, str) or (isinstance(c, list) and any(
                isinstance(x, dict) and x.get("type") == "text" for x in c))
            if real:
                texts = []
        elif o.get("type") == "assistant" and isinstance(c, list):
            texts += [x.get("text", "") for x in c if isinstance(x, dict) and x.get("type") == "text"]
    return "\n".join(texts)


def prose(t):
    t = re.sub(r"```.*?```", " ", t, flags=re.S)
    return re.sub(r"`[^`\n]*`", " ", t)


def stop(ev):
    if ev.get("stop_hook_active"):
        return
    t = last_reply(ev.get("transcript_path", ""))
    if not re.search(r"\b(neurons?|vecread|tree)\b", t, re.I):
        return
    p = prose(t)
    probs = []
    labels = sorted(set(m.group(1) for m in RETIRED.finditer(p)))
    if labels:
        probs.append("retired labels in prose: " + ", ".join(labels) +
                     " (use the plain names in research/clean/DEFINITIONS.md)")
    if REQUEST not in t:
        hits = sorted(set(m.group(0) for m in RENAME.finditer(p)))
        if hits:
            probs.append("renames or questions a locked term (" + ", ".join(hits) + ") without a "
                         "DEFINITION CHANGE REQUEST block")
    if probs:
        print(json.dumps({"decision": "block", "reason": "[definitions guard] Rewrite the reply: " +
                          "; ".join(probs) + "."}))


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    try:
        ev = json.load(sys.stdin)
    except ValueError:
        ev = {}
    {"pre": pre, "post": post, "prompt": prompt, "stop": stop}.get(mode, lambda e: None)(ev)
