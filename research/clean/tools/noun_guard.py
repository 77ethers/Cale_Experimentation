"""Noun guard (Shonu, 2026-11-27: "Again, we use noun lists. What are you doing?").

A neuron reading says what the neuron DOES (pattern A against pattern B), never which objects it likes. Earlier
guards each covered one file, one column name and one tool, and three of them were never registered
(history: memory/feedback-noun-list-history.md). This one checks every path a reading takes: Edit, Write and Bash
writes to any research Markdown file, and the chat reply (Stop hook).

Rules (each one is a regex or a word list; no judgment):
  N1 description cell: a table cell whose column header, or whose row's first cell, names a reading
     (fires, turns away, reads for, read, write, verb, job, pattern, gate, pole, positive, negative, marks, keeps out)
     holds no object / part / scene / ImageNet-class noun.
  N2 vecread table: a table whose header names vecread, Broden, concepts or "(z)", or that holds a score list. Its
     description cells hold only texture, color and material anchors with scores: copy vr.pattern_line as printed.
     A row whose "Source" cell names crops or a blind reader is exempt from N2 (N1 still applies).
  N3 prose: a line or cell that names a neuron (neuron, child, parent, channel, unit, node, n101, s3:69 ...), has a
     reading verb (fires on, reads, turns away, keeps out, marks, carries, aims, tilts ...) and 2 or more nouns.
  N4 score list: 3 or more "noun 5.2, noun 4.0, noun 3.6" items.
  V  verdict word (messy, polysemantic, is scattered ...) on a line that names a neuron, with no "tool gap" on it.
  Thing-like Broden materials (vecread.PATTERN_EXCLUDE) count as nouns. Working words (smoke job, torch, slot,
  floor, tables ...) are in GENERIC and never count.
  Measured 2026-11-27: fixtures all correct; 43 of 43 past noun-list messages caught (2 more correctly passed);
  10 of 479 replies flagged in sessions that are not about neurons, most of them neuron readings too.
  Allowed: any column whose header holds "Example"; any line that starts with "Examples"; fenced or inline code;
  quoted spans on a line that names the essay.

Usage:
  noun_guard.py post         PostToolUse hook (Edit, Write, MultiEdit, Bash). Checks only lines added since git HEAD
                             in research/**/*.md. Exit 2 with the problems (shown to Claude). Never asks Shonu.
  noun_guard.py stop         Stop hook: checks Claude's last chat reply. Blocks at most 3 times in a row.
  noun_guard.py file PATH    check a whole file
  noun_guard.py test         run the fixtures in noun_guard_fixtures.md (must fail / must pass)
  noun_guard.py build        rebuild noun_vocab.json (Broden csv files + torchvision ImageNet names; needs torch)
"""
import json
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
VOCAB = os.path.join(HERE, "noun_vocab.json")
FIXTURES = os.path.join(HERE, "noun_guard_fixtures.md")
STATE = os.path.join(HERE, ".noun_guard_stop.json")
BRODEN = os.path.join(ROOT, "research/clean/vecread/data/broden/broden1_224")
SKIP_FILES = ("noun_guard_fixtures.md",)
SKIP_DIRS = ("/archive/", "/.venv/", "/node_modules/")

# Words that are Broden or ImageNet names but also plain layout or network words in these logs.
GENERIC = set("""side top bottom front back base body column frame screen panel plate step box pole post gate switch net
light plane line edge ring rim point cell window patch field ground surface centre center head heads stage block layer
slide wave can case shade cap beam shaft arm unit node stream tower child children parent rule tree scale check path
bar structure lean cross table card link set cut rank chance kernel space map crop photo image network model reader
feeder group job order level piece share row key sign range core mark spot dot stripe band arc tip lattice grid web
dial goal blind file fire smoke torch slot ceiling floor ladder safe land pick mine board laptop stopwatch tables text
hook machine track packet trunk fork hub screen monitor keyboard mouse switch""".split())
ROWLABEL_MAX = 40          # a first cell longer than this is a claim, not a row label
DESC = re.compile(r"fires|turns? away|reads? for|\bread\b|\bwrite\b|verb|\bjob\b|pattern|\bgate\b|\bpole\b|positive|"
                  r"negative|\bmarks\b|keeps? out|what it does|push|top (?:photos|crops|concepts|firings)|reading|"
                  r"responds?|looks? for|adds|tilt", re.I)
DESC_WORDS = re.compile(DESC.pattern.replace(r"\bread\b|\bwrite\b|", ""), re.I)   # N2: a header that describes
NEURON_TAB = re.compile(r"neuron|child|parent|channel|\bunit|\bnode|version|\bkd\d|\bn\d+\b|s\d:\d+|trained|calculated|"
                        r"\b\d{1,3} \((?:cut|kept)\)", re.I)
NEURON_CTX = re.compile(NEURON_TAB.pattern + r"|\b[a-z]{1,2}\d{2,5}\b|\bpoles?\b", re.I)   # N3 / V need this
VECTAB = re.compile(r"vecread|broden|top concepts|concept scores?|\(z\)", re.I)
READVERB = re.compile(r"\bfires?\b|\breads?\b|turns? away|keeps? (?:out|away)|\bmarks?\b|\bdetects?\b|responds? to|\bjobs?\b|"
                      r"push(?:es)? (?:toward|away)|\bcarr(?:y|ies)\b|\bscores? (?:high|positive|low)|\bprefers?\b|"
                      r"\bcodes? for\b|\blets? in\b|\bis about\b|\bpoints? (?:at|toward)\b|\baims?\b|\btilts?\b", re.I)
SCORE = re.compile(r"([A-Za-z][A-Za-z'_\-]*(?: [A-Za-z'_\-]+){0,2}) [+\-]?\d*\.\d+")
VERDICT = re.compile(r"\b(messy|polysemantic|(?:is|looks|seems) scattered|incoherent|mixed bag|no clear (?:job|theme|pattern|concept)|"
                     r"not clean|is noise|a blur)\b", re.I)
EXAMPLES_LINE = re.compile(r"^[\s>*_\-|#]*examples?\b", re.I)


# ---------- vocabulary ----------

def _norm(name):
    name = re.sub(r"-(s|c)$", "", name.strip().lower())
    return name.replace("_", " ").split("-")[0].strip()


def build():
    import csv
    nouns, pattern = set(), set()
    for k in ("object", "part", "scene"):
        for r in csv.DictReader(open(os.path.join(BRODEN, f"c_{k}.csv"))):
            nouns.add(_norm(r["name"]))
    sys.path.insert(0, os.path.join(ROOT, "research/clean/vecread"))
    from vecread import PATTERN_EXCLUDE                 # thing-like materials: nouns, not pattern words
    for k in ("texture", "color", "material"):
        for r in csv.DictReader(open(os.path.join(BRODEN, f"c_{k}.csv"))):
            if _norm(r["name"]) in PATTERN_EXCLUDE:
                nouns.add(_norm(r["name"]))
                continue
            pattern.add(_norm(r["name"]))
            pattern.update(re.split(r"[\s\-]+", r["name"].lower()))
    from torchvision.models import ResNet18_Weights
    for c in ResNet18_Weights.IMAGENET1K_V1.meta["categories"]:
        nouns.add(c.strip().lower())
    sys.path.insert(0, os.path.join(ROOT, "research/clean/onecoarse/code"))
    import verb_lint
    nouns.update(n.lower() for n in verb_lint.NOUNS)
    nouns = sorted(n for n in nouns if len(n) > 2 and n not in pattern and n not in GENERIC)
    json.dump({"nouns": nouns, "pattern": sorted(pattern)}, open(VOCAB, "w"), indent=0)
    print(f"noun_vocab.json: {len(nouns)} nouns, {len(pattern)} pattern words")


_V = {}


def vocab():
    if not _V:
        v = json.load(open(VOCAB))
        words = sorted(v["nouns"], key=len, reverse=True)
        _V["noun"] = re.compile(r"\b(" + "|".join(re.escape(w) for w in words) + r")(?:s|es)?\b", re.I)
        _V["pattern"] = set(v["pattern"])
    return _V


def nouns_in(text):
    return sorted({m.group(1).lower() for m in vocab()["noun"].finditer(text)} - GENERIC)


def pattern_only(cell):
    """True if the cell is a copied pattern line: only texture / color / material words, scores and connectors."""
    t = re.sub(r"[+\-]?\d*\.\d+|\bup\b|\bdown\b|\bc\b", " ", cell, flags=re.I)
    words = [w for w in re.split(r"[^a-z]+", t.lower()) if w]
    ok = vocab()["pattern"] | {"and", "same", "as", "above", "none", "n", "a", "not", "read", "yet", "see", "row"}
    return all(w in ok for w in words)


# ---------- text cleaning ----------

def clean(text):
    text = re.sub(r"```.*?```", lambda m: "\n" * m.group(0).count("\n"), text, flags=re.S)
    return re.sub(r"`[^`\n]*`", " ", text)


def unquote(line):
    if re.search(r"essay", line, re.I):
        line = re.sub(r"\"[^\"]*\"|“[^”]*”", " ", line)
    return line


def cells(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


def is_sep(line):
    return bool(re.match(r"^\s*\|[\s:|\-]+\|\s*$", line))


# ---------- the check ----------

def check_text(text, only=None):
    """Problems in text. only = set of 1-based line numbers to report (None = all)."""
    lines = clean(text).split("\n")
    probs = []
    add = lambda n, rule, msg: probs.append((n, rule, msg)) if (only is None or n in only) else None
    i = 0
    while i < len(lines):
        ln = lines[i]
        if ln.lstrip().startswith("|") and i + 1 < len(lines) and is_sep(lines[i + 1]):
            head = cells(ln)
            body, j = [], i + 2
            while j < len(lines) and lines[j].lstrip().startswith("|"):
                body.append((j + 1, cells(lines[j])))
                j += 1
            vec = bool(VECTAB.search(ln)) or any(len(SCORE.findall(c)) >= 3 for _, r in body for c in r)
            ex_cols = {k for k, h in enumerate(head) if "example" in h.lower()}
            src_col = next((k for k, h in enumerate(head) if "source" in h.lower()), None)
            neur = bool(NEURON_TAB.search(ln)) or any(NEURON_TAB.search(r[0]) for _, r in body if r)
            for n, row in body:
                crops = src_col is not None and src_col < len(row) and re.search(r"crop|blind", row[src_col], re.I)
                for k, c in enumerate(row):
                    if k in ex_cols or not c or (k == src_col):
                        continue
                    hk = head[k] if k < len(head) else ""
                    label = k > 0 and len(row[0]) <= ROWLABEL_MAX
                    desc = neur and (bool(DESC.search(hk)) or (label and bool(DESC.search(row[0]))))
                    strong = neur and (bool(DESC_WORDS.search(hk)) or (label and bool(DESC_WORDS.search(row[0]))))
                    found = nouns_in(unquote(c))
                    if desc and found:
                        add(n, "N1", f"description cell '{hk or row[0]}' names objects {found[:6]}: {c[:90]}")
                    elif strong and vec and not crops and not pattern_only(c):
                        add(n, "N2", f"vecread table, cell '{hk or row[0]}' is free text. Copy vr.pattern_line "
                                     f"(texture / color / material) or read crops with a blind reader: {c[:90]}")
                    elif not desc and READVERB.search(c) and len(found) >= 2 and (neur or NEURON_CTX.search(c)):
                        add(n, "N3", f"reading in nouns {found[:6]}: {c[:90]}")
                    _scores(c, n, add)
                    if neur or NEURON_CTX.search(c):
                        _verdict(c, n, add)
            i = j
            continue
        if not EXAMPLES_LINE.match(ln) and not ln.lstrip().startswith("|"):
            u = unquote(ln)
            found = nouns_in(u)
            ctx = bool(NEURON_CTX.search(u))
            if READVERB.search(u) and len(found) >= 2 and ctx:
                add(i + 1, "N3", f"reading in nouns {found[:6]}: {ln.strip()[:90]}")
            _scores(u, i + 1, add)
            if ctx:
                _verdict(ln, i + 1, add)
        i += 1
    return probs


def _scores(c, n, add):
    if EXAMPLES_LINE.match(c):
        return
    items = [m.group(1).strip() for m in SCORE.finditer(c)]
    hits = [x for x in items if nouns_in(x)]
    if len(hits) >= 3:
        add(n, "N4", f"score list of objects {hits[:5]}: put it in an Examples column")


def _verdict(c, n, add):
    m = VERDICT.search(c)
    if m and "tool gap" not in c.lower():
        add(n, "V", f"verdict word '{m.group(0)}' blames the neuron. Name the tool gap instead")


# ---------- hook plumbing ----------

def in_scope(path):
    p = os.path.abspath(path)
    return (p.endswith(".md") and p.startswith(os.path.join(ROOT, "research") + os.sep)
            and os.path.basename(p) not in SKIP_FILES and not any(d in p for d in SKIP_DIRS))


def git(*args):
    return subprocess.run(["git", "-C", ROOT, *args], capture_output=True, text=True).stdout


def added_lines(path):
    rel = os.path.relpath(os.path.abspath(path), ROOT)
    if not git("ls-files", "--", rel).strip():
        return None                                   # untracked: every line is new
    out, nums = git("diff", "-U0", "HEAD", "--", rel), set()
    for m in re.finditer(r"^@@ -\S+ \+(\d+)(?:,(\d+))? @@", out, re.M):
        start, cnt = int(m.group(1)), int(m.group(2) or 1)
        nums.update(range(start, start + cnt))
    return nums


def changed_md():
    out = git("status", "--porcelain", "-uall", "--", "research")
    files = []
    for ln in out.splitlines():
        p = ln[3:].strip().strip('"')
        if " -> " in p:
            p = p.split(" -> ")[1]
        full = os.path.join(ROOT, p)
        if in_scope(full) and os.path.exists(full):
            files.append(full)
    return files


def report(probs_by_file, where):
    lines = [f"noun_guard: noun-list reading in {where}. Rewrite before you go on (Shonu, 2026-11-27).",
             "A reading = what the neuron does (pattern A against pattern B, shape / texture / layout / scale words).",
             "vecread: copy vr.pattern_line. Object names go only in an Examples column. A word reading needs crops "
             "and a blind reader (NEURON-CHECKLIST.md)."]
    for f, probs in probs_by_file:
        for n, rule, msg in probs[:12]:
            lines.append(f"  {f}:{n} [{rule}] {msg}")
    print("\n".join(lines), file=sys.stderr)


def hook_post():
    try:
        d = json.load(sys.stdin)
    except Exception:
        return 0
    tool = d.get("tool_name", "")
    if tool in ("Edit", "Write", "MultiEdit", "NotebookEdit"):
        p = (d.get("tool_input") or {}).get("file_path", "")
        files = [p] if p and in_scope(p) else []
    elif tool == "Bash":
        files = changed_md()
    else:
        return 0
    found = []
    for f in files:
        if not os.path.exists(f):
            continue
        only = added_lines(f)
        probs = check_text(open(f).read(), only)
        if probs:
            found.append((os.path.relpath(f, ROOT), probs))
    if found:
        report(found, "a research file")
        return 2
    return 0


def reply_parts(path):
    """[(uuid, text)] of Claude's text since the last real user message."""
    parts_out = []
    for line in open(path):
        try:
            d = json.loads(line)
        except Exception:
            continue
        msg = d.get("message") or {}
        if d.get("type") == "user" and not d.get("isMeta"):
            c = msg.get("content")
            if isinstance(c, str) or (isinstance(c, list) and any(p.get("type") == "text" for p in c if isinstance(p, dict))):
                parts_out = []                         # a new user turn starts a new reply
        if d.get("type") == "assistant":
            parts = msg.get("content") or []
            t = "\n".join(p.get("text", "") for p in parts if isinstance(p, dict) and p.get("type") == "text")
            if t.strip():
                parts_out.append((d.get("uuid", ""), t))
    return parts_out


def last_reply(path):
    return "\n".join(t for _, t in reply_parts(path))


def turn_files():
    """Research .md lines added this turn: the working-tree diff, plus the end-of-turn commit if it just ran
    (the turn-commit Stop hook may run before this one)."""
    found = []
    head = git("log", "-1", "--format=%ct %s").strip().split(" ", 1)
    recent = len(head) == 2 and head[1].startswith("wip: end of turn") and time.time() - int(head[0]) < 120
    files = set(changed_md())
    if recent:
        for p in git("diff", "--name-only", "HEAD~1", "HEAD", "--", "research").split():
            if in_scope(os.path.join(ROOT, p)) and os.path.exists(os.path.join(ROOT, p)):
                files.add(os.path.join(ROOT, p))
    for f in sorted(files):
        only = added_lines(f)
        if recent and only is not None:
            rel = os.path.relpath(f, ROOT)
            for m in re.finditer(r"^@@ -\S+ \+(\d+)(?:,(\d+))? @@", git("diff", "-U0", "HEAD~1", "HEAD", "--", rel), re.M):
                only.update(range(int(m.group(1)), int(m.group(1)) + int(m.group(2) or 1)))
        probs = check_text(open(f).read(), only)
        if probs:
            found.append((os.path.relpath(f, ROOT), probs))
    return found


def hook_stop():
    try:
        d = json.load(sys.stdin)
    except Exception:
        return 0
    path, sid = d.get("transcript_path"), d.get("session_id", "")
    if not path or not os.path.exists(path):
        return 0
    try:
        st = json.load(open(STATE))
    except Exception:
        st = {}
    s = st.get(sid, {"count": 0, "seen": []})
    new = [(u, t) for u, t in reply_parts(path) if u not in s["seen"]]   # parts already blocked are not re-read
    found = [("chat reply", p)] if (p := check_text("\n".join(t for _, t in new))) else []
    found += turn_files()
    if not found:
        st.pop(sid, None)
        json.dump(st, open(STATE, "w"))
        return 0
    s["count"] += 1
    s["seen"] = (s["seen"] + [u for u, _ in new])[-200:]
    st[sid] = s
    if s["count"] > 3:
        print("noun_guard: 3 blocks in a row; letting this stop through. Tell Shonu the guard may have a false hit.",
              file=sys.stderr)
        st.pop(sid, None)
        json.dump(st, open(STATE, "w"))
        return 0
    json.dump(st, open(STATE, "w"))
    report(found, "your reply or this turn's research files")
    return 2


def run_fixtures():
    text = open(FIXTURES).read()
    ok, rows = True, []
    for sec in re.split(r"(?m)^## ", text)[1:]:
        title, body = sec.split("\n", 1)
        want_fail = title.lower().startswith("must fail")
        for item in [x.strip("\n") for x in re.split(r"(?m)^---\s*$", body) if x.strip()]:
            name = item.split("\n", 1)[0].lstrip("# ").strip()
            probs = check_text(item.split("\n", 1)[1] if item.startswith("#") else item)
            good = bool(probs) == want_fail
            ok &= good
            rows.append(f"| {'PASS' if good else 'WRONG'} | {'must fail' if want_fail else 'must pass'} | {name[:70]} | "
                        f"{', '.join(sorted({r for _, r, _ in probs})) or '-'} |")
    print("| Result | Expect | Fixture | Rules hit |\n|---|---|---|---|\n" + "\n".join(rows))
    print("ALL CORRECT" if ok else "SOME WRONG")
    return 0 if ok else 1


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "post":
        sys.exit(hook_post())
    if cmd == "stop":
        sys.exit(hook_stop())
    if cmd == "build":
        build()
        sys.exit(0)
    if cmd == "test":
        sys.exit(run_fixtures())
    if cmd == "file":
        probs = check_text(open(sys.argv[2]).read())
        for n, rule, msg in probs:
            print(f"{sys.argv[2]}:{n} [{rule}] {msg}")
        sys.exit(1 if probs else 0)
    print(__doc__)
