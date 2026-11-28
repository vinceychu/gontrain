"""Net growth / shrink: initialise a bigger (or smaller) GoNet from a checkpoint.

`remap_state_dict(src_sd, dst_model)` copies every tensor that exists in both
nets and reshapes the channel (F) and depth (B) dimensions:

- F growth: the first `F_src` channels of every F-dimension are copied; the
  remaining channels are initialised so the grown net's outputs equal the
  small net's at init (to float tolerance):
    * producer side (weights/biases *producing* a channel, BN stats): new
      channels are zeroed / set to identity, so new-channel activations are 0;
    * reader side (weights *consuming* channels): new input columns keep their
      random init. They multiply zero activations at init (outputs unchanged),
      but carry nonzero gradient into the producers, so the new channels learn.
  * new residual blocks (i >= B_src): the conv2 branch (weight, bias) is
    zeroed -> the block is an exact identity at init and learns through the
    residual path (zero-init branch). conv1/gpool stay random.
- F/B shrink (e.g. distilling b6c64 -> b4c32): the overlapping top-left corner
  is copied; nothing is zeroed (there are no dst-only channels).

Works on both training (use_bn=True) and inference (use_bn=False) state dicts,
but src and dst must agree on `use_bn`.
"""

from __future__ import annotations

import re

import torch


def _src_layout(src_sd: dict[str, torch.Tensor]) -> tuple[int, int]:
    """(F_src, B_src) inferred from state-dict shapes."""
    f = int(src_sd["trunk_glin.weight"].shape[0])
    b = len({k.split(".")[1] for k in src_sd
             if re.fullmatch(r"blocks\.\d+\.conv1\.conv\.weight", k)})
    return f, b


def _has_bn(sd: dict[str, torch.Tensor]) -> bool:
    return "trunk_conv.bn.weight" in sd


def remap_state_dict(src_sd: dict[str, torch.Tensor],
                     dst_model) -> dict[str, torch.Tensor]:
    """Return a state dict for `dst_model` initialised from `src_sd`."""
    src_sd = {k: v.detach().clone() for k, v in src_sd.items()}
    dst_sd = {k: v.detach().clone() for k, v in dst_model.state_dict().items()}

    Fs, Bs = _src_layout(src_sd)
    Fd, Bd = int(dst_model.F), int(dst_model.B)
    m = min(Fs, Fd)

    if _has_bn(src_sd) != _has_bn(dst_sd):
        raise ValueError("src and dst must have the same use_bn")

    out = dict(dst_sd)  # dst random init is the base; we overwrite in place
    handled: set[str] = set()

    # --- 1-D tensors on F channels: conv/linear biases and BN params ---------
    # dst tail channels: bias -> 0; BN -> identity (w=1, b=0, mean=0, var=1)
    BN_TAIL = {"weight": 1.0, "running_var": 1.0, "bias": 0.0, "running_mean": 0.0}
    chan1_re = re.compile(
        r"(?:trunk_conv|trunk_glin|blocks\.\d+\.(?:conv1|conv2|gpool))"
        r"\.(?:conv\.)?"
        r"(?:weight|bias|bn\.(?:weight|bias|running_mean|running_var))")
    for k, d in dst_sd.items():
        if d.ndim != 1 or d.shape[0] != Fd or not chan1_re.fullmatch(k):
            continue
        s = src_sd.get(k)
        if s is None:
            continue
        handled.add(k)
        d[:m] = s[:m].to(d.dtype)
        if Fd > m:
            suffix = k.rsplit(".", 1)[1]
            tail = BN_TAIL.get(suffix, 0.0) if ".bn." in k else 0.0
            d[m:].fill_(tail)

    # --- weights ----------------------------------------------------------------
    def wcopy(k: str, zero_out_tail: bool) -> None:
        """Copy the per-dim overlap. If zero_out_tail, dst rows beyond the src
        out-dim are zeroed (new *output* channels produce 0); dst columns beyond
        the src in-dim keep their random init (new *input* channels read 0
        activations at init but pass gradient to the producers)."""
        s = src_sd.get(k)
        if s is None:
            return
        handled.add(k)
        d = out[k]
        os_ = tuple(slice(0, min(a, b)) for a, b in zip(s.shape, d.shape))
        d[os_] = s[os_].to(d.dtype)
        if zero_out_tail and d.shape[0] > s.shape[0]:
            d[s.shape[0]:].zero_()

    wcopy("trunk_conv.conv.weight", True)    # [Fd, C, 3, 3]
    wcopy("trunk_glin.weight", True)         # [Fd, G]
    wcopy("policy_conv.conv.weight", False)  # [P, Fd, 1, 1]: dim0 fixed, dim1 F-in
    wcopy("value_conv.conv.weight", False)   # [V, Fd, 1, 1]

    for i in range(Bd):
        p = f"blocks.{i}"
        new_block = i >= Bs
        for sub in ("conv1", "conv2"):
            wk = f"{p}.{sub}.conv.weight"
            bk = f"{p}.{sub}.conv.bias"
            if new_block and sub == "conv2":
                # zero-init residual branch: block is an exact identity at init
                if wk in out:
                    out[wk].zero_(); handled.add(wk)
                if bk in out:
                    out[bk].zero_(); handled.add(bk)
                continue
            wcopy(wk, True)   # [Fd, Fd, 3, 3]
        gk = f"{p}.gpool.weight"
        s = src_sd.get(gk)
        if s is not None:
            handled.add(gk)
            d = out[gk]                       # [Fd, 2Fd], layout mean[F]|max[F]
            d[:m, :m] = s[:m, :m].to(d.dtype)              # mean channels
            d[:m, Fd:Fd + m] = s[:m, Fs:Fs + m].to(d.dtype)  # max channels
            if d.shape[0] > m:
                d[m:].zero_()
            # dst-only input cols (new channels' pooled mean/max) keep random

    # num_batches_tracked counters
    for k in dst_sd:
        if k.endswith("num_batches_tracked") and k in src_sd \
                and tuple(src_sd[k].shape) == tuple(dst_sd[k].shape):
            out[k] = src_sd[k].clone()
            handled.add(k)

    # --- everything else: copy wholesale ---------------------------------------
    for k, d in dst_sd.items():
        if k in handled:
            continue
        s = src_sd.get(k)
        if s is None:
            continue                      # dst-only tensor (new block): keep init
        if tuple(s.shape) != tuple(d.shape):
            raise ValueError(
                f"{k}: cannot remap shape {tuple(s.shape)} -> {tuple(d.shape)}")
        out[k] = s.to(d.dtype).clone()

    return out
