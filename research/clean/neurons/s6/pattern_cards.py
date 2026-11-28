"""Session 6 fix (2026-11-27, Shonu: "Again, we use noun lists"): the vecread rows the session 6 entry may hold.
PATTERN = texture / color / material anchors (vr.pattern_line, copy as printed). EXAMPLES = object / part / scene
names (Examples column only). Read-only: saved weights + saved vecread dictionaries.
Output: neurons/out/s6/pattern_cards.json + printed rows."""
import json
import os
import sys

CLEAN = "/Users/shonusengupta/Cale_Experimentation/research/clean"
sys.path.insert(0, os.path.join(CLEAN, "vecread"))
import compare as C  # noqa: E402

ROWS = [("neuron 184", ("A", 184), "read"), ("trained 184", ("W50P", 90), "read")]
ROWS += [(f"child {c}", ("A", c), "read41") for c in (17, 116, 143, 500, 226, 237, 463)]
out = {}
for name, a, kind in ROWS:
    t = C.card_text(a, kinds=(kind,))[kind]
    out[name] = t
    print(f"| {name} | {t['pattern']} | {t['examples']} |")
json.dump(out, open(os.path.join(CLEAN, "neurons/out/s6/pattern_cards.json"), "w"), indent=1)
