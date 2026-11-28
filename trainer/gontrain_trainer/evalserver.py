"""Gontrain GPU eval server (DESIGN.md "GPU eval server protocol").

    python -m gontrain_trainer.evalserver --net nets/X.gtnn \
        --socket /tmp/gontrain.sock --max-batch 512 --gpu-mem-gb 4

Protocol (all little-endian):
  request: u32 n, u32 N, then n x (f32 C*N*N planes, f32 G globals)
  reply:   n x (f32 N*N+1 policy logits, f32 win_prob, f32 score_lead,
               f32 N*N ownership)

Many concurrent clients; the server dynamically batches across connections
(up to --max-batch positions or a 2 ms collection window), groups by board
size N, runs fp16 inference on CUDA (fp32 on CPU), hot-reloads the net on
SIGHUP or when the file's mtime changes, and prints evals/s every 10 s.
"""

from __future__ import annotations

import argparse
import os
import signal
import socket
import struct
import threading
import time
from pathlib import Path

import numpy as np
import torch

from .export import load_gtnn
from .model import GoNet

C_DEFAULT, G_DEFAULT = 12, 5
HEADER = struct.Struct("<II")  # n, N


class ModelHolder:
    def __init__(self, path: str, device: str):
        self.path = path
        self.device = device
        self.lock = threading.Lock()
        self.model: GoNet | None = None
        self.mtime = 0.0
        self.reload()

    def reload(self) -> None:
        m = load_gtnn(self.path, device=self.device)
        if self.device == "cuda":
            m = m.half()
        m.eval()
        with self.lock:
            self.model = m
            try:
                self.mtime = os.path.getmtime(self.path)
            except OSError:
                self.mtime = 0.0
        print(f"[evalserver] loaded {self.path}", flush=True)

    def maybe_reload(self) -> None:
        try:
            mt = os.path.getmtime(self.path)
        except OSError:
            return
        with self.lock:
            stale = mt != self.mtime
        if stale:
            print("[evalserver] net file changed, reloading", flush=True)
            self.reload()

    def get(self) -> GoNet:
        with self.lock:
            return self.model


class _Item:
    __slots__ = ("conn", "n", "N", "planes", "globals")

    def __init__(self, conn, n, N, planes, globals_):
        self.conn, self.n, self.N = conn, n, N
        self.planes, self.globals = planes, globals_


def _recv_exact(conn: socket.socket, nbytes: int) -> bytes | None:
    buf = bytearray()
    while len(buf) < nbytes:
        chunk = conn.recv(nbytes - len(buf))
        if not chunk:
            return None
        buf += chunk
    return bytes(buf)


def handle_conn(conn: socket.socket, addr, queue: "queue.Queue",
                holder: ModelHolder, max_n: int) -> None:
    try:
        while True:
            head = _recv_exact(conn, HEADER.size)
            if head is None:
                return
            n, N = HEADER.unpack(head)
            if n < 1 or n > max_n or N < 2 or N > 19:
                conn.close()
                return
            C, G = C_DEFAULT, G_DEFAULT
            per = 4 * C * N * N + 4 * G
            raw = _recv_exact(conn, n * per)
            if raw is None:
                return
            arr = np.frombuffer(raw, dtype="<f4")
            planes = np.empty((n, C, N, N), dtype=np.float32)
            globs = np.empty((n, G), dtype=np.float32)
            stride = C * N * N + G
            for i in range(n):
                row = arr[i * stride:(i + 1) * stride]
                planes[i] = row[: C * N * N].reshape(C, N, N)
                globs[i] = row[C * N * N:]
            queue.put(_Item(conn, n, N, planes, globs))
    except (ConnectionError, OSError, struct.error):
        pass
    finally:
        try:
            conn.close()
        except OSError:
            pass


def run_batch(items: list[_Item], holder: ModelHolder) -> None:
    """Group items by N, run inference, send replies."""
    model = holder.get()
    if model is None:
        return
    dev = holder.device
    groups: dict[int, list[_Item]] = {}
    for it in items:
        groups.setdefault(it.N, []).append(it)

    for N, grp in groups.items():
        n_tot = sum(it.n for it in grp)
        C, G = C_DEFAULT, G_DEFAULT
        planes = np.concatenate([it.planes for it in grp], 0)
        globs = np.concatenate([it.globals for it in grp], 0)
        pt = torch.from_numpy(planes).to(dev)
        gt = torch.from_numpy(globs).to(dev)
        if dev == "cuda":
            pt = pt.half()
            gt = gt.half()
        with torch.no_grad():
            out = model(pt, gt)
        pol = out["policy_logits"].float().cpu().numpy().astype("<f4")
        val = torch.softmax(out["value_logits"].float(), dim=1)[:, 0].cpu().numpy().astype("<f4")
        sco = out["score"].float().cpu().numpy().astype("<f4")
        own = out["ownership"].float().cpu().numpy().astype("<f4")

        idx = 0
        for it in grp:
            nn_ = N * N
            parts = []
            for j in range(it.n):
                k = idx + j
                parts.append(np.concatenate([
                    pol[k], [val[k]], [sco[k]], own[k],
                ]))
            idx += it.n
            payload = np.concatenate(parts).astype("<f4").tobytes()
            try:
                it.conn.sendall(payload)
            except OSError:
                pass


def batcher(queue, holder: ModelHolder, max_batch: int, stats) -> None:
    while True:
        first = queue.get()
        items = [first]
        total = first.n
        deadline = time.monotonic() + 0.002
        # collect up to max_batch positions or 2 ms
        while total < max_batch:
            remaining = deadline - time.monotonic()
            if remaining <= 0 and total > 0:
                # keep draining whatever is already queued, no waiting
                try:
                    it = queue.get_nowait()
                except Exception:
                    break
            else:
                try:
                    it = queue.get(timeout=max(remaining, 0.0005))
                except Exception:
                    break
            items.append(it)
            total += it.n
        try:
            run_batch(items, holder)
            stats["evals"] += total
        except Exception as e:
            print(f"[evalserver] batch error: {e}", flush=True)
        try:
            holder.maybe_reload()
        except Exception as e:  # partial/corrupt file: keep serving the old net
            print(f"[evalserver] reload failed, keeping current net: {e}", flush=True)


def stats_printer(stats, stop: threading.Event) -> None:
    start = time.time()
    last, t0 = stats["evals"], start
    while not stop.wait(10.0):
        now, t = stats["evals"], time.time()
        print(f"[evalserver] {now/(t-start):9.1f} evals/s avg, {(now-last)/(t-t0):.0f} last interval",
              flush=True)
        last, t0 = now, t


def _nice():
    try:
        os.nice(15)
    except OSError:
        pass


def serve(net: str, socket_path: str, max_batch: int = 512,
          gpu_mem_gb: float = 4.0) -> None:
    _nice()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        total = torch.cuda.get_device_properties(0).total_memory
        frac = min(1.0, gpu_mem_gb * (1 << 30) / total)
        torch.cuda.set_per_process_memory_fraction(frac)

    holder = ModelHolder(net, device)

    import queue as queue_mod
    q = queue_mod.Queue()
    stats = {"evals": 0}

    reload_event = threading.Event()

    def on_hup(signum, frame):
        reload_event.set()

    try:
        signal.signal(signal.SIGHUP, on_hup)
    except ValueError:
        pass  # not in main thread (e.g. tests); mtime polling still works

    bt = threading.Thread(target=batcher, args=(q, holder, max_batch, stats),
                          daemon=True)
    bt.start()

    # mtime/SIGHUP check inside batcher loop via maybe_reload; also poll event
    def reload_poller():
        while True:
            if reload_event.wait(1.0):
                reload_event.clear()
                try:
                    holder.reload()
                except Exception as e:
                    print(f"[evalserver] reload failed, keeping current net: {e}", flush=True)

    threading.Thread(target=reload_poller, daemon=True).start()
    threading.Thread(target=stats_printer, args=(stats, threading.Event()), daemon=True).start()

    path = Path(socket_path)
    if path.exists():
        path.unlink()
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(str(path))
    srv.listen(256)
    print(f"[evalserver] listening on {socket_path} (device={device})", flush=True)

    max_n = 4096
    while True:
        conn, addr = srv.accept()
        threading.Thread(target=handle_conn,
                         args=(conn, addr, q, holder, max_n), daemon=True).start()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", required=True)
    ap.add_argument("--socket", required=True)
    ap.add_argument("--max-batch", type=int, default=512)
    ap.add_argument("--gpu-mem-gb", type=float, default=4.0)
    args = ap.parse_args()
    serve(args.net, args.socket, args.max_batch, args.gpu_mem_gb)


if __name__ == "__main__":
    main()
