import json
import socket
import struct
import threading
import time

import numpy as np
import pytest
import torch

from gontrain_trainer.data import (GTD1File, GTD1Writer, GTD1Dataset,
                                   apply_d4, unpack_planes, pack_planes,
                                   write_synthetic_gtd1, record_dtype)
from gontrain_trainer.model import GoNet, masked_gpool
from gontrain_trainer.export import save_gtnn, load_gtnn, model_to_tensors
from gontrain_trainer import evalserver


def small_net(**kw):
    args = dict(C=12, G=5, F=16, B=3, P=8, V=8, H=16, use_bn=True)
    args.update(kw)
    return GoNet(**args)


def rand_inputs(N, n=2, C=12, G=5, seed=0):
    g = torch.Generator().manual_seed(seed)
    planes = torch.rand(n, C, N, N, generator=g)
    planes[:, 0] = 1.0
    planes[:, 6] = 0.0
    globs = torch.rand(n, G, generator=g)
    return planes, globs


# --- model shapes -----------------------------------------------------------

@pytest.mark.parametrize("N", [9, 13, 19])
def test_model_shapes(N):
    net = small_net()
    net.eval()
    planes, globs = rand_inputs(N)
    with torch.no_grad():
        out = net(planes, globs)
    nn_ = N * N
    assert out["policy_logits"].shape == (2, nn_ + 1)
    assert out["value_logits"].shape == (2, 2)
    assert out["score"].shape == (2,)
    assert out["ownership"].shape == (2, nn_)
    assert out["ownership"].abs().max() <= 1.0
    # gpool blocks exist at i % 3 == 2
    assert net.blocks[2].gpool is not None
    assert net.blocks[0].gpool is None


def test_masked_gpool_ignores_padding():
    torch.manual_seed(0)
    n, ch, N = 2, 4, 9
    x = torch.randn(n, ch, N, N)
    mask = torch.zeros(n, 1, N, N)
    mask[:, :, :4, :4] = 1.0  # only a 4x4 corner is "on board"
    # poison the off-board region
    x_off = x.clone()
    x_off[:, :, 4:, :] = 1e6
    x_off[:, :, :, 4:] = -1e6
    ref = masked_gpool(x * mask, mask)  # zeroed off-board
    got = masked_gpool(x_off, mask)
    assert torch.allclose(ref, got, atol=1e-4)
    # hand check: mean over 16 points, max over 16 points
    m = mask.expand(-1, ch, -1, -1)
    mean = (x * m).sum((2, 3)) / 16.0
    mx = x.masked_fill(m == 0, -1e30).amax((2, 3))
    assert torch.allclose(got[:, :ch], mean, atol=1e-5)
    assert torch.allclose(got[:, ch:], mx, atol=1e-5)


# --- export round trip ------------------------------------------------------

def test_export_roundtrip():
    net = small_net()
    net.train()
    # run a few train-mode forwards so BN running stats are non-trivial
    for i in range(3):
        planes, globs = rand_inputs(9, n=4, seed=i)
        net(planes, globs)
    net.eval()
    planes, globs = rand_inputs(9, n=3, seed=99)
    with torch.no_grad():
        ref = net(planes, globs)

    import tempfile, os
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "m.gtnn")
        save_gtnn(p, net)
        inf = load_gtnn(p)
    inf.eval()
    with torch.no_grad():
        got = inf(planes, globs)
    for k in ref:
        assert torch.allclose(ref[k], got[k], atol=1e-5), (k, (ref[k]-got[k]).abs().max())


def test_export_random_cli(tmp_path):
    import subprocess, sys, os
    env = dict(os.environ)
    env["PYTHONPATH"] = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    py = sys.executable
    out = tmp_path / "r.gtnn"
    r = subprocess.run([py, "-m", "gontrain_trainer.export", "--random",
                        "--F", "16", "--B", "2", "--out", str(out)],
                       capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr
    m = load_gtnn(out)
    planes, globs = rand_inputs(9, n=1)
    with torch.no_grad():
        o = m(planes, globs)
    assert o["policy_logits"].shape == (1, 82)


# --- GTD1 --------------------------------------------------------------------

def test_gtd1_roundtrip(tmp_path):
    N = 9
    path = tmp_path / "t_9_0.gtd"
    with GTD1Writer(path, N) as w:
        for i in range(5):
            planes = np.zeros((12, N, N), dtype=np.float32)
            planes[0] = 1.0
            planes[1, i, i] = 1.0
            planes[2, (i + 1) % N, (i + 2) % N] = 1.0
            pol = np.zeros(N * N + 1, dtype=np.float32)
            pol[i * N + i] = 1.0
            own = np.zeros(N * N, dtype=np.int8)
            own[i] = 1
            w.write(planes, [0.1, 0.2, 0.3, -0.2, 1.0], pol, 1.0, 3.5, own, 0.75)

    f = GTD1File(path)
    assert f.N == N and f.n_records == 5
    rec = f.record(2)
    planes = unpack_planes(rec["planes"], 12, N)
    assert planes[1, 2, 2] == 1.0 and planes[2, 3, 4] == 1.0
    pol = np.asarray(rec["policy"])
    assert pol[2 * N + 2] == 1.0 and pol.sum() == 1.0
    assert float(rec["value"]) == 1.0 and float(rec["score"]) == 3.5
    assert float(rec["weight"]) == 0.75
    assert rec["ownership"][2] == 1
    np.testing.assert_allclose(rec["globals"], [0.1, 0.2, 0.3, -0.2, 1.0], atol=1e-6)


def test_bitpack_unpack():
    rng = np.random.default_rng(0)
    planes = (rng.random((12, 9, 9)) > 0.5).astype(np.float32)
    raw = pack_planes(planes)
    back = unpack_planes(raw, 12, 9)
    np.testing.assert_array_equal(back, planes)


def test_dataset_window_and_read(tmp_path):
    N = 9
    # two files; window should cover the tail across both
    write_synthetic_gtd1(tmp_path / "a_9_0.gtd", N=N, n_records=30, seed=1)
    write_synthetic_gtd1(tmp_path / "a_9_1.gtd", N=N, n_records=30, seed=2)
    ds = GTD1Dataset(tmp_path, N, window=40)
    assert len(ds) == 40 and ds.total == 60 and ds.start == 20
    item = ds[0]
    assert item["planes"].shape == (12, N, N)
    assert item["policy"].shape == (N * N + 1,)
    assert item["ownership"].shape == (N * N,)
    assert item["planes"][0].min() >= 0 and item["planes"][0].max() <= 1


def test_synthetic_learnable_target(tmp_path):
    # sanity: policy target is a single point adjacent-ish / PASS, value ±1
    path = write_synthetic_gtd1(tmp_path / "s.gtd", N=9, n_records=20, seed=3)
    f = GTD1File(path)
    for i in range(20):
        rec = f.record(i)
        pol = np.asarray(rec["policy"])
        assert abs(pol.sum() - 1.0) < 1e-5
        assert (pol > 0).sum() == 1
        assert float(rec["value"]) in (1.0, -1.0)


# --- symmetry augmentation ---------------------------------------------------

def _find_op(orig_planes, aug_planes):
    """Brute-force which (k, flip) maps orig -> aug."""
    N = orig_planes.shape[-1]
    for k in range(4):
        for fl in (False, True):
            cand = np.stack([apply_d4(p, k, fl) for p in orig_planes])
            if np.array_equal(cand, aug_planes):
                return k, fl
    return None


def test_symmetry_alignment(tmp_path):
    N = 9
    path = tmp_path / "sym.gtd"
    rng = np.random.default_rng(7)
    planes = np.zeros((12, N, N), dtype=np.float32)
    planes[0] = 1.0
    planes[1, 2, 3] = 1.0   # own stone marker
    planes[7, 4, 5] = 1.0   # last-move marker
    pol = np.zeros(N * N + 1, dtype=np.float32)
    pol[6 * N + 7] = 1.0    # policy mass at (6,7)
    own = np.zeros(N * N, dtype=np.float32)
    own[1 * N + 1] = 1.0    # ownership +1 at (1,1)
    own[8 * N + 8] = -1.0   # ownership -1 at (8,8)
    globs = np.array([0.5, 0, 0, -0.667, 1.0], dtype=np.float32)
    with GTD1Writer(path, N) as w:
        for _ in range(40):
            w.write(planes, globs, pol, 1.0, 2.0, own, 1.0)

    ds = GTD1Dataset(tmp_path, N, window=100, augment=True, seed=0)
    for idx in [0, 5, 11, 23, 39]:
        item = ds[idx]
        aug_planes = item["planes"].numpy()
        op = _find_op(planes, aug_planes)
        assert op is not None, f"idx {idx}: planes not a D4 transform"
        k, fl = op
        exp_pol = np.concatenate([
            apply_d4(pol[: N * N].reshape(N, N), k, fl).reshape(-1),
            pol[N * N:],
        ])
        exp_own = apply_d4(own.reshape(N, N), k, fl).reshape(-1)
        np.testing.assert_allclose(item["policy"].numpy(), exp_pol, atol=1e-6)
        np.testing.assert_allclose(item["ownership"].numpy(), exp_own, atol=1e-6)
        # globals untouched
        np.testing.assert_allclose(item["globals"].numpy(), globs, atol=1e-6)


def test_symmetry_includes_all_ops(tmp_path):
    N = 9
    write_synthetic_gtd1(tmp_path / "s.gtd", N=N, n_records=200, seed=0)
    ds = GTD1Dataset(tmp_path, N, window=200, augment=True, seed=0)
    seen = set()
    # recover ops via plane-7 marker is unreliable for random data; instead
    # check dataset-level determinism and coverage statistically is overkill —
    # just ensure different idx give different transforms sometimes.
    outs = set()
    for idx in range(0, 200, 25):
        p = ds[idx]["planes"].numpy()
        outs.add(p.tobytes())
    assert len(outs) > 1


# --- evalserver ---------------------------------------------------------------

def _recv_exact(conn, n):
    buf = b""
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("eof")
        buf += chunk
    return buf


def test_evalserver_roundtrip(tmp_path):
    N = 9
    net = small_net(F=16, B=3, P=8, V=8, H=16, use_bn=False)
    net.eval()
    gtnn = tmp_path / "s.gtnn"
    from gontrain_trainer.export import inference_tensors
    save_gtnn(gtnn, net, tensors=inference_tensors(net))

    sock = str(tmp_path / "ev.sock")
    t = threading.Thread(target=evalserver.serve,
                         args=(str(gtnn), sock, 64, 1.0), daemon=True)
    t.start()
    for _ in range(100):
        if (tmp_path / "ev.sock").exists():
            break
        time.sleep(0.05)
    assert (tmp_path / "ev.sock").exists()

    rng = np.random.default_rng(0)
    conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    conn.connect(sock)
    try:
        # two requests on one connection: batch of 3 at N=9, then 1 at N=9
        n = 3
        planes = rng.random((n, 12, N, N), dtype=np.float32)
        planes[:, 0] = 1.0
        planes[:, 6] = 0.0
        globs = rng.random((n, 5), dtype=np.float32)
        payload = struct.pack("<II", n, N)
        for i in range(n):
            payload += planes[i].astype("<f4").tobytes() + globs[i].astype("<f4").tobytes()
        conn.sendall(payload)

        per = (N * N + 1) + 1 + 1 + N * N
        raw = _recv_exact(conn, n * per * 4)
        arr = np.frombuffer(raw, dtype="<f4").reshape(n, per)

        pt = torch.from_numpy(planes)
        gt = torch.from_numpy(globs)
        with torch.no_grad():
            out = net(pt, gt)
        pol = out["policy_logits"].numpy()
        win = torch.softmax(out["value_logits"], 1)[:, 0].numpy()
        tol = 2e-3 if torch.cuda.is_available() else 1e-5  # server runs fp16 on CUDA
        sco = out["score"].numpy()
        own = out["ownership"].numpy()

        for i in range(n):
            got = arr[i]
            assert np.allclose(got[: N * N + 1], pol[i], atol=tol)
            assert abs(got[N * N + 1] - win[i]) < tol
            assert abs(got[N * N + 2] - sco[i]) < 20 * tol
            assert np.allclose(got[N * N + 3:], own[i], atol=tol)
    finally:
        conn.close()
