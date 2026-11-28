"""Gontrain trainer.

    python -m gontrain_trainer.train --data DIR --window 2000000 --size 9 \
        --F 64 --B 6 --batch 256 --steps 2000 --lr 2e-3 \
        --init prev.pt --out runs/ID --export nets/ID.gtnn

Optimizer: AdamW (decoupled weight decay). Chosen over SGD+momentum because it
trains well out of the box for the short runs typical of this loop without
per-layer LR or warmup tuning; weight decay is folded into the optimizer
(--wd, default 1e-4) which doubles as the L2 term.

Losses (all means over the batch):
  policy    soft-target CE, weighted per-record by GTD1 `weight`
            (fast-search positions have weight 0). Off-board points and
            points marked illegal (plane 6) are masked to -inf first,
            matching engine-side masking; PASS is always allowed.
  value     CE on win/loss (value > 0 -> class 0 (DESIGN.md: o[0] = win logit)).
  score     smooth-L1 (Huber) on score/20, i.e. errors measured in units of
            20 points so typical margins are O(1).
  ownership mean per-point squared error x 1.5:  implemented as
            1.5/(N*N) * sum over points of squared error (per-sample mean
            over batch), so the per-point weight is exactly 1.5/N^2 and the
            total stays O(1) at every board size.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .data import GTD1Dataset
from .ema import EMA
from .export import save_gtnn
from .model import GoNet
from .remap import remap_state_dict


def _nice():
    try:
        os.nice(15)
    except OSError:
        pass


def _policy_mask(planes: torch.Tensor) -> torch.Tensor:
    """[n, N*N+1] bool: allowed policy positions (on-board, not plane-6 illegal,
    plus PASS)."""
    n, _, N, _ = planes.shape
    on_board = planes[:, 0].flatten(1) > 0.5
    illegal = planes[:, 6].flatten(1) > 0.5
    allowed = (on_board & ~illegal)
    return torch.cat([allowed, torch.ones(n, 1, dtype=torch.bool, device=planes.device)], 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--window", type=int, default=2_000_000)
    ap.add_argument("--size", type=int, default=9)
    ap.add_argument("--C", type=int, default=12)
    ap.add_argument("--G", type=int, default=5)
    ap.add_argument("--F", type=int, default=64)
    ap.add_argument("--B", type=int, default=6)
    ap.add_argument("--P", type=int, default=32)
    ap.add_argument("--V", type=int, default=32)
    ap.add_argument("--H", type=int, default=64)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--init", type=str, default=None)
    ap.add_argument("--grow-from", type=str, default=None,
                    help="init a (possibly larger/smaller) net from this ckpt "
                         "via remap_state_dict; mutually exclusive with --init")
    ap.add_argument("--out", required=True)
    ap.add_argument("--export", type=str, default=None,
                    help="GTNN path; exports the EMA weights when --ema-decay > 0")
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--print-every", type=int, default=50)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpu-mem-gb", type=float, default=6.0)
    ap.add_argument("--own-weight", type=float, default=1.5,
                    help="ownership loss = own_weight/(N*N) * sum sq err")
    ap.add_argument("--clip", type=float, default=5.0,
                    help="max grad norm (0 disables)")
    ap.add_argument("--warmup-steps", type=int, default=100,
                    help="linear LR warmup at the start of each generation")
    ap.add_argument("--lr-min", type=float, default=0.0,
                    help="cosine LR floor as a fraction of --lr (0 = decay to 0)")
    ap.add_argument("--ema-decay", type=float, default=0.999,
                    help="EMA decay for exported weights; 0 disables")
    ap.add_argument("--q-weight", type=float, default=0.5,
                    help="blend weight for GTD1-v2 q_value/q_score targets "
                         "(0 = ignore q fields, final outcome/score only)")
    args = ap.parse_args()

    if args.init and args.grow_from:
        raise SystemExit("--init and --grow-from are mutually exclusive")

    _nice()
    torch.manual_seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        total = torch.cuda.get_device_properties(0).total_memory
        frac = min(1.0, args.gpu_mem_gb * (1 << 30) / total)
        torch.cuda.set_per_process_memory_fraction(frac)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    autocast_dtype = torch.bfloat16
    use_amp = True  # bf16 autocast works on both cuda and cpu

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "log.tsv"

    ds = GTD1Dataset(args.data, args.size, window=args.window, seed=args.seed,
                     C=args.C, G=args.G)
    if len(ds) == 0:
        raise SystemExit(f"no GTD1 records of size {args.size} in {args.data}")
    print(f"dataset: {len(ds)} positions in window (total {ds.total}), "
          f"{len(ds.files)} files, size {args.size}")

    dl = DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=args.workers,
                    drop_last=True, pin_memory=(device == "cuda"), persistent_workers=args.workers > 0)

    model = GoNet(C=args.C, G=args.G, F=args.F, B=args.B, P=args.P, V=args.V, H=args.H,
                  use_bn=True).to(device)
    ckpt = None
    if args.grow_from:
        ckpt = torch.load(args.grow_from, map_location="cpu", weights_only=False)
        sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        new_sd = remap_state_dict(sd, model)
        model.load_state_dict(new_sd)
        src_cfg = ckpt.get("config", {}) if isinstance(ckpt, dict) else {}
        print(f"grown from {args.grow_from} "
              f"(F {src_cfg.get('F', '?')}->{args.F}, B {src_cfg.get('B', '?')}->{args.B})")
    elif args.init:
        ckpt = torch.load(args.init, map_location="cpu", weights_only=False)
        sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        model.load_state_dict(sd)
        print(f"initialized from {args.init}")

    ema = EMA(model, args.ema_decay) if args.ema_decay > 0 else None

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    if args.init and isinstance(ckpt, dict) and "optimizer" in ckpt:
        try:
            opt.load_state_dict(ckpt["optimizer"])
            for g in opt.param_groups:  # keep this run's schedule settings
                g["lr"], g["weight_decay"] = args.lr, args.wd
                g.setdefault("initial_lr", args.lr)
            print("restored optimizer state")
        except Exception as e:  # shape change (new F/B): fresh moments
            print(f"optimizer state not restored: {e}")

    N = args.size
    nn_ = N * N
    own_w = args.own_weight / (nn_)

    # per-generation LR schedule: linear warmup then cosine to --lr-min fraction
    warmup = max(1, args.warmup_steps)
    lr_lo = args.lr_min

    def lr_at(s: int) -> float:
        if s <= warmup:
            return args.lr * s / warmup
        t = min(1.0, (s - warmup) / max(1, args.steps - warmup))
        return args.lr * (lr_lo + 0.5 * (1.0 - lr_lo) * (1.0 + math.cos(math.pi * t)))

    tsv = open(log_path, "w", newline="")
    writer = csv.writer(tsv, delimiter="\t")
    writer.writerow(["step", "policy_loss", "value_loss", "score_loss",
                     "own_loss", "policy_acc", "value_acc", "pos_per_s", "lr"])

    model.train()
    t0 = time.time()
    seen = 0
    it = iter(dl)
    step = 0
    accum = {"pl": 0.0, "vl": 0.0, "sl": 0.0, "ol": 0.0, "pa": 0.0, "va": 0.0}
    accum_n = 0

    while step < args.steps:
        try:
            batch = next(it)
        except StopIteration:
            it = iter(dl)
            batch = next(it)

        planes = batch["planes"].to(device, non_blocking=True)
        globs = batch["globals"].to(device, non_blocking=True)
        pol_t = batch["policy"].to(device, non_blocking=True)
        val_raw = batch["value"].to(device)
        val_t_hard = (val_raw <= 0).long()  # class 0 = win
        score_t = batch["score"].to(device, non_blocking=True)
        own_t = batch["ownership"].to(device, non_blocking=True)
        w_t = batch["weight"].to(device, non_blocking=True)
        # GTD1 v2 auxiliary targets (NaN for v1 records); check presence on CPU
        # to avoid a GPU sync every step
        any_qv = bool(torch.isfinite(batch["q_value"]).any())
        any_qs = bool(torch.isfinite(batch["q_score"]).any())
        qv_t = batch["q_value"].to(device, non_blocking=True)
        qs_t = batch["q_score"].to(device, non_blocking=True)
        has_qv = torch.isfinite(qv_t)
        has_qs = torch.isfinite(qs_t)

        with torch.autocast(device_type=device, dtype=autocast_dtype, enabled=use_amp):
            out = model(planes, globs)

        # policy: mask illegal/off-board, soft-target CE weighted by record weight
        logits = out["policy_logits"].float()
        allowed = _policy_mask(planes)
        logits = logits.masked_fill(~allowed, float("-inf"))
        logp = F.log_softmax(logits, dim=1)
        # 0 * -inf = nan on masked points: only sum where the target has mass
        pol_loss_per = -torch.where(pol_t > 0, pol_t * logp, torch.zeros_like(logp)).sum(1)
        wsum = w_t.sum().clamp_min(1e-6)
        pol_loss = (pol_loss_per * w_t).sum() / wsum
        with torch.no_grad():
            m = w_t > 0
            pol_acc = ((logits.argmax(1) == pol_t.argmax(1)) & m).float().sum() \
                / m.float().sum().clamp_min(1.0)

        val_logits = out["value_logits"].float()
        if args.q_weight > 0 and any_qv:
            # blend the hard outcome with the root search value (q_value is on
            # the same [-1,1] scale as `value`: +1 = win for the side to move)
            win = (val_raw > 0).float()
            q_win = (qv_t.clamp(-1.0, 1.0) + 1.0) * 0.5
            wq = args.q_weight
            p_win = torch.where(has_qv, (1 - wq) * win + wq * q_win, win)
            val_t = torch.stack([p_win, 1.0 - p_win], dim=1)  # soft CE target
            val_loss = F.cross_entropy(val_logits, val_t)
        else:
            val_loss = F.cross_entropy(val_logits, val_t_hard)
        val_acc = (val_logits.argmax(1) == val_t_hard).float().mean()

        if args.q_weight > 0 and any_qs:
            score_t = torch.where(has_qs, (1 - args.q_weight) * score_t
                                  + args.q_weight * qs_t, score_t)
        score_loss = F.smooth_l1_loss(out["score"].float() / 20.0, score_t / 20.0)

        own_pred = out["ownership"].float()
        own_loss = ((own_pred - own_t) ** 2).sum(-1).mean() * own_w

        loss = pol_loss + val_loss + score_loss + own_loss
        if not bool(torch.isfinite(loss)):
            raise RuntimeError(f"non-finite loss at step {step + 1}: {loss.item()}")

        cur_lr = lr_at(step + 1)
        for g in opt.param_groups:
            g["lr"] = cur_lr

        opt.zero_grad(set_to_none=True)
        loss.backward()
        if args.clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
        opt.step()
        if ema is not None:
            ema.update(model)

        step += 1
        seen += planes.shape[0]
        accum["pl"] += pol_loss.item(); accum["vl"] += val_loss.item()
        accum["sl"] += score_loss.item(); accum["ol"] += own_loss.item()
        accum["pa"] += pol_acc.item(); accum["va"] += val_acc.item()
        accum_n += 1

        if step % args.print_every == 0 or step == args.steps:
            pps = seen / max(time.time() - t0, 1e-9)
            print(f"step {step:6d}  pol {accum['pl']/accum_n:.4f} "
                  f"val {accum['vl']/accum_n:.4f} score {accum['sl']/accum_n:.4f} "
                  f"own {accum['ol']/accum_n:.4f}  pacc {accum['pa']/accum_n:.3f} "
                  f"vacc {accum['va']/accum_n:.3f}  {pps:8.0f} pos/s", flush=True)
            writer.writerow([step, f"{accum['pl']/accum_n:.6f}", f"{accum['vl']/accum_n:.6f}",
                             f"{accum['sl']/accum_n:.6f}", f"{accum['ol']/accum_n:.6f}",
                             f"{accum['pa']/accum_n:.6f}", f"{accum['va']/accum_n:.6f}",
                             f"{pps:.1f}", f"{opt.param_groups[0]['lr']:.2e}"])
            tsv.flush()
            accum = {k: 0.0 for k in accum}
            accum_n = 0

        if step % args.save_every == 0 or step == args.steps:
            ckpt = {
                "model": model.state_dict(),
                "config": {"C": args.C, "G": args.G, "F": args.F, "B": args.B,
                           "P": args.P, "V": args.V, "H": args.H},
                "step": step,
                "optimizer": opt.state_dict(),
            }
            if ema is not None:
                ckpt["ema"] = ema.state_dict()
            torch.save(ckpt, out_dir / "ckpt_last.pt")

    tsv.close()

    if args.export:
        if ema is not None:
            ema_model = GoNet(C=args.C, G=args.G, F=args.F, B=args.B,
                              P=args.P, V=args.V, H=args.H, use_bn=True)
            ema_model.load_state_dict(ema.state_dict())
            save_gtnn(args.export, ema_model)
            print(f"exported {args.export} (EMA, decay {args.ema_decay})")
        else:
            save_gtnn(args.export, model)
            print(f"exported {args.export}")


if __name__ == "__main__":
    main()
