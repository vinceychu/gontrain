"""GTD1 reader + shuffling windowed dataset (DESIGN.md "Self-play data format").

GTD1 file layout (all little-endian):
  magic [u8;4] = b"GTD1", version u32 = 1, N u32, C u32 (=12), G u32 (=5)
  record:
    planes     u8  x ceil(C*N*N/8)   bit-packed, plane-major then point, LSB first
    globals    f32 x G
    policy     f32 x (N*N+1)         normalised root visit distribution
    value      f32                   final result for side to move: +1/-1
    score      f32                   final TT score margin for side to move
    ownership  i8  x N*N             +1 own, -1 opp, 0 dame/seki
    weight     f32                   policy-loss weight

GTD1 v2 appends two f32 fields to each record (after `weight`):
    q_value    f32   root search value for the side to move (same [-1,1] scale
                     as `value`: +1 = certain win); NaN-safe, ignored if absent
    q_score    f32   root search score estimate in points (same units as `score`)
The trainer blends them into the value/score targets when present
(--q-weight); v1 files yield NaN and train exactly as before.

The dataset exposes a sliding window over the most recent `window` positions
across all matching *.gtd files in a directory (files ordered by name; the
window is the suffix of the concatenation, KataGo-style).
"""

from __future__ import annotations

import math
import struct
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

GTD1_MAGIC = b"GTD1"
GTD1_VERSION = 1


def planes_nbytes(C: int, N: int) -> int:
    return (C * N * N + 7) // 8


def record_dtype(N: int, C: int = 12, G: int = 5, version: int = 1) -> np.dtype:
    nn = N * N
    fields = [
        ("planes", "u1", (planes_nbytes(C, N),)),
        ("globals", "<f4", (G,)),
        ("policy", "<f4", (nn + 1,)),
        ("value", "<f4"),
        ("score", "<f4"),
        ("ownership", "i1", (nn,)),
        ("weight", "<f4"),
    ]
    if version >= 2:
        fields += [("q_value", "<f4"), ("q_score", "<f4")]
    return np.dtype(fields)


def record_size(N: int, C: int = 12, G: int = 5, version: int = 1) -> int:
    return record_dtype(N, C, G, version).itemsize


HEADER_SIZE = 4 + 4 * 4  # magic + version,N,C,G


def unpack_planes(raw: np.ndarray, C: int, N: int) -> np.ndarray:
    """u8 bit-packed planes -> float32 [C, N, N]."""
    bits = np.unpackbits(np.asarray(raw, dtype=np.uint8), bitorder="little",
                         count=C * N * N)
    return bits.reshape(C, N, N).astype(np.float32)


def pack_planes(planes: np.ndarray) -> np.ndarray:
    """float/bool [C,N,N] -> u8 bit-packed (inverse of unpack_planes)."""
    C, N, _ = planes.shape
    bits = (np.asarray(planes).reshape(-1) > 0.5).astype(np.uint8)
    return np.packbits(bits, bitorder="little")


class GTD1Writer:
    """Writes GTD1 files (used by tests and synthetic-data generation)."""

    def __init__(self, path: str | Path, N: int, C: int = 12, G: int = 5,
                 version: int = 1):
        self.path = Path(path)
        self.N, self.C, self.G, self.version = N, C, G, version
        self.dt = record_dtype(N, C, G, version)
        self.f = open(self.path, "wb")
        self.f.write(GTD1_MAGIC)
        self.f.write(struct.pack("<4I", version, N, C, G))
        self.n = 0

    def write(self, planes, globals_, policy, value, score, ownership, weight,
              q_value=None, q_score=None) -> None:
        N, C, G = self.N, self.C, self.G
        rec = np.zeros((), dtype=self.dt)
        rec["planes"] = pack_planes(np.asarray(planes, dtype=np.float32))
        rec["globals"] = np.asarray(globals_, dtype="<f4")
        rec["policy"] = np.asarray(policy, dtype="<f4")
        rec["value"] = np.float32(value)
        rec["score"] = np.float32(score)
        rec["ownership"] = np.asarray(ownership, dtype=np.int8)
        rec["weight"] = np.float32(weight)
        if self.version >= 2:
            rec["q_value"] = np.float32(value if q_value is None else q_value)
            rec["q_score"] = np.float32(score if q_score is None else q_score)
        rec.tofile(self.f)
        self.n += 1

    def close(self) -> None:
        self.f.close()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


class GTD1File:
    """Read-only view of one GTD1 file via memmap."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        with open(self.path, "rb") as f:
            head = f.read(HEADER_SIZE)
        if head[:4] != GTD1_MAGIC:
            raise ValueError(f"{self.path}: bad magic")
        self.version, self.N, self.C, self.G = struct.unpack("<4I", head[4:20])
        if self.version > 2:
            raise ValueError(f"{self.path}: unsupported GTD1 version {self.version}")
        self.dt = record_dtype(self.N, self.C, self.G, self.version)
        size = self.path.stat().st_size
        self.n_records = max(0, (size - HEADER_SIZE) // self.dt.itemsize)
        self._mm_cache = None  # opened lazily: only files inside the window hold an fd

    @property
    def _mm(self):
        if self._mm_cache is None:
            self._mm_cache = np.memmap(self.path, dtype=self.dt, mode="r",
                                       offset=HEADER_SIZE, shape=(self.n_records,))
        return self._mm_cache

    def record(self, i: int):
        return self._mm[i]

    def planes(self, i: int) -> np.ndarray:
        return unpack_planes(self._mm[i]["planes"], self.C, self.N)


# --- dihedral symmetry (8-fold) -------------------------------------------

def _d4_ops(N: int):
    """Return list of 8 index permutations mapping output flat idx -> input flat idx.

    Each op is rot90(k) optionally followed by fliplr, expressed as a
    permutation `perm` such that out.flat[i] = in.flat[perm[i]] applied to a
    reshaped (N,N) grid. We implement via 2-D numpy ops instead; this helper
    just enumerates (k, flip) pairs.
    """
    return [(k, fl) for k in range(4) for fl in (False, True)]


def apply_d4(x2d: np.ndarray, k: int, flip: bool) -> np.ndarray:
    """Apply rot90(k) then optional fliplr to an (N,N) array (contiguous out)."""
    y = np.rot90(x2d, k)
    if flip:
        y = np.fliplr(y)
    return np.ascontiguousarray(y)


class GTD1Dataset(Dataset):
    """Windowed dataset over the most recent `window` GTD1 records of size N.

    Files are ordered by name; the window is the suffix of the concatenation
    of all matching files (most recent records). __getitem__ applies a
    deterministic-per-index random dihedral transform (seed, idx) to planes,
    policy (PASS entry untouched) and ownership consistently.
    """

    def __init__(self, data_dir: str | Path, size: int, window: int = 2_000_000,
                 augment: bool = True, seed: int = 0, C: int = 12, G: int = 5):
        self.size, self.window, self.augment = size, window, augment
        self.seed = seed
        self.C, self.G = C, G

        files = []
        # oldest first by mtime (name as tiebreak): the window is the most recent records
        for p in sorted(Path(data_dir).glob("*.gtd"), key=lambda q: (q.stat().st_mtime, q.name)):
            try:
                hdr = GTD1File(p)
            except Exception:
                continue
            if hdr.N == size and hdr.C == C and hdr.G == G and hdr.n_records > 0:
                files.append(hdr)
        # keep only files that overlap the window (suffix of the concatenation)
        kept, acc = [], 0
        for f in reversed(files):
            if acc >= window:
                break
            kept.append(f)
            acc += f.n_records
        files = kept[::-1]
        self.files = files
        counts = np.array([f.n_records for f in files], dtype=np.int64)
        self.cum = np.concatenate([[0], np.cumsum(counts)])
        self.total = int(self.cum[-1])
        self.start = max(0, self.total - window)
        self.len = self.total - self.start
        self._ops = _d4_ops(size)

    def __len__(self) -> int:
        return self.len

    def _locate(self, idx: int):
        """global position (0-based within concatenation) -> (file, rec)."""
        g = self.start + idx
        fi = int(np.searchsorted(self.cum, g, side="right") - 1)
        fi = min(fi, len(self.files) - 1)
        return self.files[fi], g - int(self.cum[fi])

    def __getitem__(self, idx: int):
        f, rec_i = self._locate(idx)
        rec = f.record(rec_i)
        N = self.size
        planes = unpack_planes(rec["planes"], self.C, N)
        policy = np.array(rec["policy"], dtype=np.float32, copy=True)
        ownership = np.array(rec["ownership"], dtype=np.float32, copy=True)
        globs = np.array(rec["globals"], dtype=np.float32, copy=True)
        value = float(rec["value"])
        score = float(rec["score"])
        weight = float(rec["weight"])
        # v2 records carry root search targets; v1 -> NaN (train.py falls back)
        has_q = "q_value" in rec.dtype.names
        q_value = float(rec["q_value"]) if has_q else float("nan")
        q_score = float(rec["q_score"]) if has_q else float("nan")

        if self.augment:
            rng = np.random.default_rng()  # fresh transform every time a row is drawn
            k, fl = self._ops[int(rng.integers(8))]
            planes = np.stack([apply_d4(p, k, fl) for p in planes])
            pol2d = apply_d4(policy[: N * N].reshape(N, N), k, fl).reshape(-1)
            policy = np.concatenate([pol2d, policy[N * N:]])
            ownership = apply_d4(ownership.reshape(N, N), k, fl).reshape(-1)

        return {
            "planes": torch.from_numpy(planes),
            "globals": torch.from_numpy(globs),
            "policy": torch.from_numpy(policy),
            "value": torch.tensor(value, dtype=torch.float32),
            "score": torch.tensor(score, dtype=torch.float32),
            "ownership": torch.from_numpy(ownership),
            "weight": torch.tensor(weight, dtype=torch.float32),
            "q_value": torch.tensor(q_value, dtype=torch.float32),
            "q_score": torch.tensor(q_score, dtype=torch.float32),
        }


def write_synthetic_gtd1(path: str | Path, N: int = 9, n_records: int = 1000,
                         seed: int = 0) -> Path:
    """Write a small synthetic GTD1 file with a learnable target (for tests/smoke).

    Target policy: mass on an empty point adjacent to the last-move plane
    (plane 7 = move 1 ply ago); value = sign of a pseudo stone-difference
    computed from planes 1/2; score = 5 * value; ownership = sign(own-opp)
    clipped to [-1,1]; weight = 1.
    """
    rng = np.random.default_rng(seed)
    path = Path(path)
    with GTD1Writer(path, N) as w:
        for _ in range(n_records):
            planes = (rng.random((12, N, N)) < 0.15).astype(np.float32)
            planes[0] = 1.0
            planes[6] = 0.0  # no illegal points: keep targets consistent with mask
            # last move marker
            lm = np.zeros((N, N), dtype=np.float32)
            r, c = rng.integers(0, N, 2)
            lm[r, c] = 1.0
            planes[7] = lm
            own = int((planes[1] > 0).sum())
            opp = int((planes[2] > 0).sum())
            diff = own - opp
            value = 1.0 if diff >= 0 else -1.0
            score = 5.0 * value

            # policy target: an empty neighbour of the last move (fallback: any empty)
            neigh = np.zeros((N, N), dtype=bool)
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                rr, cc = r + dr, c + dc
                if 0 <= rr < N and 0 <= cc < N:
                    neigh[rr, cc] = True
            empt = (planes[0] - planes[1] - planes[2]) > 0.5
            cand = neigh & empt
            if not cand.any():
                cand = empt
            pts = np.argwhere(cand)
            tgt = np.zeros(N * N + 1, dtype=np.float32)
            if len(pts):
                tgt[:] = 0.0
                i = int(rng.integers(len(pts)))
                tgt[pts[i, 0] * N + pts[i, 1]] = 1.0
            else:
                tgt[N * N] = 1.0  # PASS

            ownership = np.clip(planes[1] - planes[2], -1, 1).astype(np.float32).reshape(-1)
            # zero out dame-ish noise to keep it learnable
            ownership = np.where(np.abs(ownership) < 0.5, 0.0, ownership)
            globs = np.array([0.5, 0.0, 0.0, (N - 13) / 6.0, 1.0], dtype=np.float32)
            w.write(planes, globs, tgt, value, score, ownership.astype(np.int8), 1.0)
    return path
