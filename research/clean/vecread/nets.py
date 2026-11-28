"""The networks vecread can read (added 2026-11-27: the same tool on the smaller networks, one shared concept scale).

Each network gets its own dictionary from the same Broden photos, in its own channel coordinates. Files carry the
network's tag (vecread.NETS). A is the default and keeps its old file names.

  load(net)            the model (CPU, eval)
  writes(m, space)     every write into the space, 3 x 3 summed, bn2-scaled, one row per writing channel:
                         s3   = layer3[1] writes, s4b0 = layer4[0] writes, s4b1 = layer4[1] writes
  reads(m)             every layer4[0] inner read kernel (conv1 row x bn1 scale), flattened = an s3k vector
  reads(m, 1)          every layer4[1] inner read kernel, flattened = an s4k vector (session 6, 2026-11-27)

Network objects (picked by the neuron study, research/clean/neurons/SESSIONS.md):
  A      torchvision ResNet-18 IMAGENET1K_V1
  W50P   W50P_s0_ph4: A cut to 50% (A's channels), then trained (best 50% network, KL .58)
  W50R   W50R_s0: 50% widths, trained from a random start
  W95    W95P_s0: A cut to 95% (A's channels), then trained (best 95% net, KL .0978)
  W5     W5R_s0_x4: 5% widths, trained from a random start (best 5% net, KL 3.5039)

Our calculated builds keep A's stream channels: read their vectors with net="A".
"""
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
CLEAN = os.path.dirname(HERE)
D = os.path.join(CLEAN, "neuron/results/coarse/r18/distill_whole")
STUDENTS = {"W95": "W95P_s0", "W50P": "W50P_s0_ph4", "W50R": "W50R_s0", "W5": "W5R_s0_x4"}


def load(net):
    torch.set_grad_enabled(False)
    if net == "A":
        import torchvision
        m = torchvision.models.resnet18(weights="IMAGENET1K_V1")
    elif net in STUDENTS:
        sys.path.insert(0, os.path.join(CLEAN, "distill"))
        import wide18
        dd = torch.load(os.path.join(D, f"{STUDENTS[net]}.pt"), map_location="cpu", weights_only=False)
        m = wide18.Student(tuple(dd["widths"]))
        m.load_state_dict(dd["state"])
    else:
        raise ValueError(net)
    m = m.cpu().eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def _scale(bn):
    return (bn.weight / (bn.running_var + bn.eps).sqrt()).detach().numpy()


def writes(m, space):
    b = {"s3": m.layer3[1], "s4b0": m.layer4[0], "s4b1": m.layer4[1]}[space]
    W = b.conv2.weight.detach().numpy()
    return (W * _scale(b.bn2)[:, None, None, None]).sum((2, 3)).T          # (writers, stream width)


def reads(m, block=0):
    """block 0: layer4[0] inner reads (s3k vectors). block 1: layer4[1] inner reads (s4k vectors, 9 x s4 width)."""
    b = m.layer4[block]
    W = b.conv1.weight.detach().numpy()
    return (W * _scale(b.bn1)[:, None, None, None]).reshape(W.shape[0], -1)  # (inner, 9 x s3 width)


def widths(m):
    return int(m.layer3[1].conv2.out_channels), int(m.layer4[1].conv2.out_channels)
