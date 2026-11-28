"""Compare any two neurons, read and write, across A and the trained 95 / 50 / 5% networks (2026-11-27).

A neuron = (net, layer4.0 inner channel). Read = conv1 row x bn1 scale (space s3k). Write = conv2 column x bn2 scale,
3 x 3 summed (space s4b0). Each vector is read in its OWN network's dictionary. Two vectors are compared by the
Spearman correlation of their concept profiles (vecread.compare_nets). Rank = where the second neuron falls when every
neuron of its network is ranked against the first (vecread.best_matches); 1 = best match.

Our calculated builds keep A's stream channels: pass their vectors with net "A" (read_vec / write_vec take raw vectors).

    import compare as C
    C.match(("A", 184), ("W50P", 90))     # read + write: Spearman and rank of b among its net
    C.top(("A", 184), "W5")               # best 5 matches in W5, read and write
    C.card(("W95", 177))                  # read card + write card (concept names = comparison scale only)

layer4.1 inner neurons (session 6, 2026-11-27): kind "read41" = layer4[1] conv1 row x bn1 scale (space s4k).
    C.match(("A", 17), ("W50P", 5), kinds=("read41",))
"""
import numpy as np

import nets
import vecread as vr

SPACE = {"read": "s3k", "write": "s4b0", "read41": "s4k"}
KIND = {"read": "read", "write": "write", "read41": "read"}     # tool metric per kind
_M, _V, _D, _H = {}, {}, {}, {}


def vecs(net):
    if net not in _V:
        _M[net] = nets.load(net)
        _V[net] = {"write": nets.writes(_M[net], "s4b0"), "read": nets.reads(_M[net]), "read41": nets.reads(_M[net], 1)}
    return _V[net]


def dic(net, kind):
    if (net, kind) not in _D:
        _D[net, kind] = vr.Dictionary(SPACE[kind], net=net)
    return _D[net, kind]


def held(net):
    if net not in _H:
        _H[net] = vr.Held(net=net)
    return _H[net]


def match(a, b, kinds=("read", "write")):
    """a, b = (net, channel). For each kind: Spearman of the two profiles, rank of b among all neurons of b's net."""
    out = {}
    for kind in kinds:
        va, vb = vecs(a[0])[kind][a[1]], vecs(b[0])[kind]
        r = vr.compare_nets(dic(a[0], kind), va, dic(b[0], kind), vb[b[1]], KIND[kind], top=0)
        bm = vr.best_matches(dic(a[0], kind), va, dic(b[0], kind), vb, KIND[kind])
        out[kind] = {"spearman": r["spearman"], "rank": bm["order"].index(b[1]) + 1, "of": len(vb),
                     "top5_shared": r["top5_shared"]}
    return out


def top(a, net2, k=5, kinds=("read", "write")):
    """Best k matches of neuron a among all layer4.0 inner neurons of net2: [(channel, Spearman), ...] per kind."""
    out = {}
    for kind in kinds:
        bm = vr.best_matches(dic(a[0], kind), vecs(a[0])[kind][a[1]], dic(net2, kind), vecs(net2)[kind], KIND[kind], top=k)
        out[kind] = bm["top"]
    return out


def card(a, kinds=("read", "write"), with_examples=True):
    return {kind: vr.read_vector(dic(a[0], kind), vecs(a[0])[kind][a[1]], KIND[kind],
                                 held=held(a[0]) if with_examples else None) for kind in kinds}


def card_text(a, kinds=("read", "write")):
    """The rows a log may hold for neuron a. PATTERN = texture / color / material anchors only (copy as is).
    EXAMPLES = object / part / scene names (Examples column only). A word reading comes from crops, not from here."""
    c = card(a, kinds, with_examples=False)
    return {kind: {"pattern": vr.pattern_line(c[kind]), "examples": vr.examples_line(c[kind])} for kind in kinds}
