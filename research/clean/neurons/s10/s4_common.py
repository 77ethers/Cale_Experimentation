"""Session 10 shared Stage-4 core: cached Stage-3 features, exact weight extraction/injection,
cut definitions, and fast Stage-4 evaluation with bootstrap CIs.

Calculation inputs: weights + generic input (r18_self_n256_k32_s1.pt). Real photos: scoring & training experiments only.
"""
import copy
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

CLEAN = "/Users/shonusengupta/Cale_Experimentation/research/clean"
for p in ("distill", "distill/tree", "distill/fanout"):
    if os.path.join(CLEAN, p) not in sys.path:
        sys.path.insert(0, os.path.join(CLEAN, p))

import board  # noqa: E402
import build as TB  # noqa: E402
from train_whole import split as split_fn  # noqa: E402

OUT = os.path.join(CLEAN, "neurons/out/s10")
os.makedirs(OUT, exist_ok=True)
CACHE_PATH = os.path.join(OUT, "cache_s3.pt")
DEV = "mps" if torch.backends.mps.is_available() else "cpu"


def load_A():
    return board.r18_A().cpu().eval()


def kl_rows(z_ref, z):
    lr = F.log_softmax(z_ref.float(), dim=1)
    ls = F.log_softmax(z.float(), dim=1)
    return (lr.exp() * (lr - ls)).sum(dim=1)


def extract_stage4_weights(m):
    """Return bn-folded Stage-4 weights as float32 numpy arrays."""
    b0, b1 = m.layer4[0], m.layer4[1]
    s1_40, t1_40 = TB._bn_affine(b0.bn1)
    s2_40, t2_40 = TB._bn_affine(b0.bn2)
    sd, td = TB._bn_affine(b0.downsample[1])
    s1_41, t1_41 = TB._bn_affine(b1.bn1)
    s2_41, t2_41 = TB._bn_affine(b1.bn2)

    R40_ker = (b0.conv1.weight * s1_40[:, None, None, None]).detach().cpu().numpy()   # (512, 256, 3, 3)
    R40_sum = R40_ker.sum((2, 3))                                                      # (512, 256)
    R40_ctr = R40_ker[:, :, 1, 1]                                                      # (512, 256)
    W40_ker = (b0.conv2.weight * s2_40[:, None, None, None]).detach().cpu().numpy()   # (512 out, 512 in, 3, 3)
    W40_sum = W40_ker.sum((2, 3)).T                                                    # (512 in, 512 out)
    SKIP = (b0.downsample[0].weight[:, :, 0, 0] * sd[:, None]).detach().cpu().numpy().T  # (256 s3, 512 out)

    R41_ker = (b1.conv1.weight * s1_41[:, None, None, None]).detach().cpu().numpy()   # (512, 512, 3, 3)
    R41_sum = R41_ker.sum((2, 3))                                                      # (512, 512)
    W41_ker = (b1.conv2.weight * s2_41[:, None, None, None]).detach().cpu().numpy()   # (512 out, 512 in, 3, 3)
    W41_sum = W41_ker.sum((2, 3)).T                                                    # (512 in, 512 out)
    return dict(
        s1_40=s1_40.detach().cpu(), t1_40=t1_40.detach().cpu(),
        s2_40=s2_40.detach().cpu(), t2_40=t2_40.detach().cpu(),
        sd=sd.detach().cpu(), td=td.detach().cpu(),
        s1_41=s1_41.detach().cpu(), t1_41=t1_41.detach().cpu(),
        s2_41=s2_41.detach().cpu(), t2_41=t2_41.detach().cpu(),
        R40_ker=R40_ker, R40_sum=R40_sum, R40_ctr=R40_ctr,
        W40_ker=W40_ker, W40_sum=W40_sum, SKIP=SKIP,
        R41_ker=R41_ker, R41_sum=R41_sum, W41_ker=W41_ker, W41_sum=W41_sum,
    )


def delete_layer40(A, D):
    """Return a copy of A with layer4.0 inner channels D zeroed out."""
    m = copy.deepcopy(A)
    if len(D) == 0:
        return m
    idx = torch.as_tensor(D, dtype=torch.long)
    with torch.no_grad():
        b0 = m.layer4[0]
        b0.conv1.weight[idx] = 0.0
        b0.bn1.weight[idx] = 0.0
        b0.bn1.bias[idx] = 0.0
        b0.conv2.weight[:, idx] = 0.0
    return m


def delete_layer41(A, D):
    """Return a copy of A with layer4.1 inner channels D zeroed out."""
    m = copy.deepcopy(A)
    if len(D) == 0:
        return m
    idx = torch.as_tensor(D, dtype=torch.long)
    with torch.no_grad():
        b1 = m.layer4[1]
        b1.conv1.weight[idx] = 0.0
        b1.bn1.weight[idx] = 0.0
        b1.bn1.bias[idx] = 0.0
        b1.conv2.weight[:, idx] = 0.0
    return m


def add_skip_delta(m, dSKIP):
    """Inject folded skip delta dSKIP (256 s3, 512 s4b0) into m.layer4[0].downsample[0].weight."""
    b0 = m.layer4[0]
    sd, _ = TB._bn_affine(b0.downsample[1])
    assert float(sd.abs().min()) > 1e-6, "Zero downsample BN scale"
    d = torch.as_tensor(dSKIP, dtype=b0.downsample[0].weight.dtype, device=b0.downsample[0].weight.device)
    with torch.no_grad():
        b0.downsample[0].weight[:, :, 0, 0] += d.T / sd[:, None]
    return m


def get_cuts():
    """Return dict of Stage-4 layer4.0 cuts (oc_ladder n=11,64,192,384 and W50P general 50% cut) + layer4.1 50% cut."""
    cuts = {}
    for n in (11, 64, 192, 384):
        meta = json.load(open(os.path.join(CLEAN, f"onecoarse/results/oc_ladder/n{n}/oc_ladder.json")))
        D = sorted(meta["D"])
        K = [i for i in range(512) if i not in set(D)]
        cuts[f"n{n}"] = dict(name=f"n{n}", D=D, K=K, layer="4.0")
    sc = torch.load(
        os.path.join(CLEAN, "neuron/results/coarse/r18/distill_whole/W50P_s0_ph4_scores.pt"),
        map_location="cpu",
        weights_only=False,
    )
    k40 = set(map(int, sc["kept"]["inner"][3][0]))
    cuts["w50p_40"] = dict(
        name="w50p_40",
        D=sorted(i for i in range(512) if i not in k40),
        K=sorted(k40),
        layer="4.0",
    )
    k41 = set(map(int, sc["kept"]["inner"][3][1]))
    cuts["w50p_41"] = dict(
        name="w50p_41",
        D=sorted(i for i in range(512) if i not in k41),
        K=sorted(k41),
        layer="4.1",
    )
    return cuts


@torch.no_grad()
def _compute_s3_and_logits(A, x_tensor, bs=128):
    A_dev = A.to(DEV).eval()
    s3_list, z_list = [], []
    for i in range(0, len(x_tensor), bs):
        xb = x_tensor[i:i + bs].to(DEV).float()
        s3 = A_dev.layer3(A_dev.layer2(A_dev.layer1(A_dev.maxpool(A_dev.relu(A_dev.bn1(A_dev.conv1(xb)))))))
        h = A_dev.layer4(s3)
        z = A_dev.fc(torch.flatten(A_dev.avgpool(h), 1))
        s3_list.append(s3.half().cpu())
        z_list.append(z.float().cpu())
    return torch.cat(s3_list), torch.cat(z_list)


def load_or_build_cache(n_train=2000, n_held=1000, n_test=1000):
    """Build or load cached frozen Stage-3 activations & full-network logits for train/held/test + generic input."""
    if os.path.exists(CACHE_PATH):
        c = torch.load(CACHE_PATH, map_location="cpu", weights_only=False)
        if (len(c["train"]["s3"]) == n_train and len(c["held"]["s3"]) == n_held and len(c["test"]["s3"]) == n_test):
            return c

    A = load_A()
    sys.path.insert(0, os.path.join(CLEAN, "neuron", "coarse"))
    import r18  # noqa: E402
    ph = r18.net.Photos("read")
    sp = split_fn(ph.lab)

    def pick_rows(split_name, n):
        rows = sp[split_name]
        # Deterministic class-balanced ordering: take 1 per class first, then 2nd per class, etc.
        k = {"train": 28, "held": 2, "test": 5}[split_name]
        order = np.concatenate([np.arange(j, len(rows), k) for j in range(k)])
        return rows[order][:n]

    out = {}
    for split_name, n in (("train", n_train), ("held", n_held), ("test", n_test)):
        rows = pick_rows(split_name, n)
        xs = torch.cat([ph.tensor(rows[a:a + 500]).half() for a in range(0, len(rows), 500)])
        s3, zA = _compute_s3_and_logits(A, xs)
        out[split_name] = dict(s3=s3, zA=zA, labels=ph.lab[rows].astype(np.int64), rows=rows.astype(np.int64))

    # Generic input (ZERO real ImageNet photos)
    X_gen = torch.load(os.path.join(CLEAN, "distill/fanout/cache/r18_self_n256_k32_s1.pt"), weights_only=True).float()
    s3_gen, z_gen = _compute_s3_and_logits(A, X_gen)
    out["gen"] = dict(s3=s3_gen, zA=z_gen)

    # Sanity check against cached r18_A_test1000.pt if present
    ref_p = os.path.join(CLEAN, "distill/fanout/cache/r18_A_test1000.pt")
    if os.path.exists(ref_p) and n_test == 1000:
        z_ref = torch.load(ref_p, weights_only=True)
        diff = float((out["test"]["zA"] - z_ref).abs().max())
        assert diff < 1e-3, f"Test logits mismatch vs board cache: {diff}"

    torch.save(out, CACHE_PATH)
    return out


@torch.no_grad()
def forward_stage4(m, s3, bs=256):
    """Run ONLY Stage 4 (layer4 + avgpool + fc) on cached s3 features."""
    m_dev = m.to(DEV).eval()
    zs = []
    for i in range(0, len(s3), bs):
        xb = s3[i:i + bs].to(DEV).float()
        h = m_dev.layer4(xb)
        z = m_dev.fc(torch.flatten(m_dev.avgpool(h), 1))
        zs.append(z.float().cpu())
    return torch.cat(zs)


def eval_stage4(m, split_dict, kl_Z=None, masks=None):
    """Evaluate Stage-4 model m on a cached split dict -> KL, top-1, agree, and subset recoveries."""
    z = forward_stage4(m, split_dict["s3"])
    zA = split_dict["zA"]
    kl = kl_rows(zA, z).numpy().astype(np.float64)
    lab = split_dict["labels"]
    pred = z.argmax(1).numpy()
    predA = zA.argmax(1).numpy()
    res = dict(
        kl=float(kl.mean()),
        top1=float((pred == lab).mean()),
        agree=float((pred == predA).mean()),
    )
    if kl_Z is not None:
        res["rec_all"] = float(1.0 - kl.mean() / max(kl_Z.mean(), 1e-12))
    if masks:
        for k, idx in masks.items():
            idx = np.asarray(idx)
            res[f"kl_{k}"] = float(kl[idx].mean())
            if kl_Z is not None:
                res[f"rec_{k}"] = float(1.0 - kl[idx].mean() / max(kl_Z[idx].mean(), 1e-12))
    return res, kl


def paired_boot_diff(kl_a, kl_b, kl_z, idx=None, n_boot=1000, seed=0):
    """Paired bootstrap 95% CI for recovery(a) - recovery(b) = (kl_b - kl_a) / kl_z."""
    rng = np.random.default_rng(seed)
    if idx is not None:
        kl_a, kl_b, kl_z = kl_a[idx], kl_b[idx], kl_z[idx]
    n = len(kl_a)
    rec = lambda x: 1.0 - x.mean() / max(kl_z.mean(), 1e-12)
    diff = rec(kl_a) - rec(kl_b)
    samples = []
    for _ in range(n_boot):
        j = rng.integers(0, n, n)
        z_m = max(kl_z[j].mean(), 1e-12)
        samples.append((kl_b[j].mean() - kl_a[j].mean()) / z_m)
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return dict(diff=round(float(diff), 4), ci95=[round(float(lo), 4), round(float(hi), 4)])
