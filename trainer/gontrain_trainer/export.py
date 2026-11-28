"""GTNN v1 export/import (DESIGN.md "Net file format").

Tensor names:
  trunk.conv.w/b, trunk.glin.w/b,
  blocks.{i}.conv1.w/b, blocks.{i}.conv2.w/b, blocks.{i}.gpool.w/b (i%3==2),
  policy.conv.w/b, policy.conv2.w/b, policy.pass.w/b,
  value.conv.w/b, value.own.w/b, value.fc1.w/b, value.fc2.w/b.
conv weights [out][in][kh][kw], linear weights [out][in].
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .model import GoNet

MAGIC = b"GTNN"
VERSION = 1


def _fold_conv_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> tuple[torch.Tensor, torch.Tensor]:
    """Fold eval-mode BN into conv weight/bias. Returns (w, b) numpy."""
    scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    w = conv.weight * scale[:, None, None, None]
    b = (conv.bias - bn.running_mean) * scale + bn.bias
    return w.detach().cpu().numpy().astype("<f4"), b.detach().cpu().numpy().astype("<f4")


def _lin_wb(lin: nn.Linear) -> tuple[np.ndarray, np.ndarray]:
    return (lin.weight.detach().cpu().numpy().astype("<f4"),
            lin.bias.detach().cpu().numpy().astype("<f4"))


def model_to_tensors(model: GoNet) -> dict[str, np.ndarray]:
    """Export a GoNet (use_bn=True, eval mode) to GTNN tensors."""
    assert model.use_bn, "model_to_tensors expects the training model (with BN)"
    model.eval()
    t: dict[str, np.ndarray] = {}

    def conv_pair(prefix: str, conv_mod) -> None:
        w, b = _fold_conv_bn(conv_mod.conv, conv_mod.bn)
        t[prefix + ".w"] = w
        t[prefix + ".b"] = b

    def lin_pair(prefix: str, lin: nn.Linear) -> None:
        w, b = _lin_wb(lin)
        t[prefix + ".w"] = w
        t[prefix + ".b"] = b

    conv_pair("trunk.conv", model.trunk_conv)
    lin_pair("trunk.glin", model.trunk_glin)

    for i, blk in enumerate(model.blocks):
        p = f"blocks.{i}"
        conv_pair(f"{p}.conv1", blk.conv1)
        conv_pair(f"{p}.conv2", blk.conv2)
        if blk.gpool is not None:
            lin_pair(f"{p}.gpool", blk.gpool)

    conv_pair("policy.conv", model.policy_conv)
    conv_pair("policy.conv2", model.policy_conv2)
    lin_pair("policy.pass", model.policy_pass)

    conv_pair("value.conv", model.value_conv)
    conv_pair("value.own", model.value_own)
    lin_pair("value.fc1", model.value_fc1)
    lin_pair("value.fc2", model.value_fc2)
    return t


def inference_tensors(model: GoNet) -> dict[str, np.ndarray]:
    """Export a use_bn=False inference model (conv bias already final)."""
    assert not model.use_bn
    model.eval()
    t: dict[str, np.ndarray] = {}

    def conv_pair(prefix: str, conv_mod) -> None:
        t[prefix + ".w"] = conv_mod.conv.weight.detach().cpu().numpy().astype("<f4")
        t[prefix + ".b"] = conv_mod.conv.bias.detach().cpu().numpy().astype("<f4")

    def lin_pair(prefix: str, lin: nn.Linear) -> None:
        w, b = _lin_wb(lin)
        t[prefix + ".w"] = w
        t[prefix + ".b"] = b

    conv_pair("trunk.conv", model.trunk_conv)
    lin_pair("trunk.glin", model.trunk_glin)
    for i, blk in enumerate(model.blocks):
        p = f"blocks.{i}"
        conv_pair(f"{p}.conv1", blk.conv1)
        conv_pair(f"{p}.conv2", blk.conv2)
        if blk.gpool is not None:
            lin_pair(f"{p}.gpool", blk.gpool)
    conv_pair("policy.conv", model.policy_conv)
    conv_pair("policy.conv2", model.policy_conv2)
    lin_pair("policy.pass", model.policy_pass)
    conv_pair("value.conv", model.value_conv)
    conv_pair("value.own", model.value_own)
    lin_pair("value.fc1", model.value_fc1)
    lin_pair("value.fc2", model.value_fc2)
    return t


def save_gtnn(path: str | Path, model: GoNet, tensors: dict[str, np.ndarray] | None = None) -> None:
    """Write GTNN v1. If tensors is None, export from model (must have BN)."""
    if tensors is None:
        tensors = model_to_tensors(model) if model.use_bn else inference_tensors(model)
    C, G, F, B, P, V, H = model.C, model.G, model.F, model.B, model.P, model.V, model.H
    with open(path, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<8I", VERSION, C, G, F, B, P, V, H))
        f.write(struct.pack("<I", len(tensors)))
        for name in sorted(tensors):
            arr = np.ascontiguousarray(tensors[name], dtype="<f4")
            nb = name.encode("ascii")
            f.write(struct.pack("<I", len(nb)))
            f.write(nb)
            f.write(struct.pack("<I", arr.ndim))
            for d in arr.shape:
                f.write(struct.pack("<I", int(d)))
            f.write(arr.tobytes(order="C"))


def load_gtnn(path: str | Path, device: str | torch.device = "cpu") -> GoNet:
    """Read a GTNN file into an inference-only GoNet (use_bn=False)."""
    data = Path(path).read_bytes()
    if data[:4] != MAGIC:
        raise ValueError(f"{path}: bad magic")
    off = 4
    (version, C, G, F, B, P, V, H) = struct.unpack_from("<8I", data, off)
    off += 32
    if version != VERSION:
        raise ValueError(f"{path}: unsupported GTNN version {version}")
    (nt,) = struct.unpack_from("<I", data, off)
    off += 4

    tensors: dict[str, np.ndarray] = {}
    for _ in range(nt):
        (nl,) = struct.unpack_from("<I", data, off)
        off += 4
        name = data[off:off + nl].decode("ascii")
        off += nl
        (nd,) = struct.unpack_from("<I", data, off)
        off += 4
        dims = struct.unpack_from(f"<{nd}I", data, off)
        off += 4 * nd
        n = 1
        for d in dims:
            n *= d
        arr = np.frombuffer(data, dtype="<f4", count=n, offset=off).reshape(dims)
        off += 4 * n
        tensors[name] = arr

    model = GoNet(C=C, G=G, F=F, B=B, P=P, V=V, H=H, use_bn=False)
    sd = _gtnn_to_state_dict(tensors, model)
    model.load_state_dict(sd)
    model.eval().to(device)
    return model


def _gtnn_to_state_dict(tensors: dict[str, np.ndarray], model: GoNet) -> dict[str, torch.Tensor]:
    """Map GTNN names to GoNet state_dict keys."""

    # GTNN base name -> GoNet module path (params live at <mod>.conv.* for
    # _Conv wrappers, <mod>.* for plain Linear)
    CONV_MODS = {"trunk.conv": "trunk_conv", "policy.conv": "policy_conv",
                 "policy.conv2": "policy_conv2", "value.conv": "value_conv",
                 "value.own": "value_own"}
    LIN_MODS = {"trunk.glin": "trunk_glin", "policy.pass": "policy_pass",
                "value.fc1": "value_fc1", "value.fc2": "value_fc2"}

    sd: dict[str, torch.Tensor] = {}
    for name, arr in tensors.items():
        if name.endswith(".w"):
            base, suf = name[:-2], "weight"
        elif name.endswith(".b"):
            base, suf = name[:-2], "bias"
        else:
            raise ValueError(f"bad tensor name {name!r}")

        if base in CONV_MODS:
            key = f"{CONV_MODS[base]}.conv.{suf}"
        elif base in LIN_MODS:
            key = f"{LIN_MODS[base]}.{suf}"
        elif base.startswith("blocks."):
            _, i, sub = base.split(".")
            mod = f"blocks.{i}.{sub}"
            key = f"{mod}.conv.{suf}" if sub in ("conv1", "conv2") else f"{mod}.{suf}"
        else:
            raise ValueError(f"bad tensor name {name!r}")

        sd[key] = torch.from_numpy(np.array(arr, copy=True)).float()
    return sd


def _dump_ref(model: GoNet, N: int, path: str, n_pos: int = 4) -> None:
    """Write inputs+outputs for random positions (engine parity reference)."""
    g = torch.Generator().manual_seed(1234)
    entries = []
    with torch.no_grad():
        for _ in range(n_pos):
            planes = (torch.rand(1, model.C, N, N, generator=g) > 0.5).float()
            planes[:, 0] = 1.0  # ensure on-board mask is all ones-ish
            planes[:, 6] = 0.0
            globs = torch.rand(1, model.G, generator=g)
            out = model(planes, globs)
            entries.append({
                "planes": planes[0].numpy().astype(float).tolist(),
                "globals": globs[0].numpy().astype(float).tolist(),
                "policy_logits": out["policy_logits"][0].numpy().astype(float).tolist(),
                "value_logits": out["value_logits"][0].numpy().astype(float).tolist(),
                "win_prob": float(torch.softmax(out["value_logits"], 1)[0, 0]),
                "score": float(out["score"][0]),
                "ownership": out["ownership"][0].numpy().astype(float).tolist(),
            })
    with open(path, "w") as f:
        json.dump({"N": N, "C": model.C, "G": model.G, "positions": entries}, f)


def main() -> None:
    ap = argparse.ArgumentParser(description="Export a Gontrain net to GTNN v1")
    ap.add_argument("--random", action="store_true", help="random-init net (net0 alternative)")
    ap.add_argument("--ckpt", type=str, default=None, help="training checkpoint .pt to export")
    ap.add_argument("--F", type=int, default=64)
    ap.add_argument("--B", type=int, default=6)
    ap.add_argument("--P", type=int, default=32)
    ap.add_argument("--V", type=int, default=32)
    ap.add_argument("--H", type=int, default=64)
    ap.add_argument("--size", type=int, default=9, help="board size for --dump-ref")
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--dump-ref", type=str, default=None, help="write parity reference JSON")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if args.ckpt:
        ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        cfg = ckpt.get("config", {}) if isinstance(ckpt, dict) else {}
        F = cfg.get("F", args.F); B = cfg.get("B", args.B)
        P = cfg.get("P", args.P); V = cfg.get("V", args.V); H = cfg.get("H", args.H)
        model = GoNet(F=F, B=B, P=P, V=V, H=H, use_bn=True)
        sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        if isinstance(ckpt, dict) and "ema" in ckpt:
            sd = ckpt["ema"]  # checkpoints store EMA weights alongside raw
            print("exporting EMA weights from checkpoint")
        model.load_state_dict(sd)
    elif args.random:
        model = GoNet(C=12, G=5, F=args.F, B=args.B, P=args.P, V=args.V, H=args.H,
                      use_bn=True)
        torch.manual_seed(args.seed)
        # re-init with the default kaiming scheme under our seed for reproducibility
        for m in model.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_uniform_(m.weight, a=5 ** 0.5)
                nn.init.zeros_(m.bias)
    else:
        ap.error("one of --random or --ckpt is required")

    save_gtnn(args.out, model)
    print(f"wrote {args.out}")

    if args.dump_ref:
        # parity reference comes from the *inference* model actually written
        inf = load_gtnn(args.out)
        _dump_ref(inf, args.size, args.dump_ref)
        print(f"wrote {args.dump_ref}")


if __name__ == "__main__":
    main()
