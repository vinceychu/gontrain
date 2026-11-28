"""Tests for training-strength features: EMA, net growth (remap), GTD1 v2,
anchors.tsv parsing and elo_report."""

import importlib.util
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

from gontrain_trainer.data import (GTD1File, GTD1Writer, GTD1Dataset,
                                   write_synthetic_gtd1)
from gontrain_trainer.ema import EMA
from gontrain_trainer.export import save_gtnn, load_gtnn
from gontrain_trainer.model import GoNet
from gontrain_trainer.remap import remap_state_dict

TRAINER_DIR = Path(__file__).resolve().parent.parent
ROOT = TRAINER_DIR.parent
SCRIPTS = ROOT / "scripts"


def _load_script(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


elo_report = _load_script("elo_report", SCRIPTS / "elo_report.py")


def small_net(F=8, B=3, use_bn=False, seed=0):
    torch.manual_seed(seed)
    return GoNet(C=12, G=5, F=F, B=B, P=4, V=4, H=8, use_bn=use_bn)


def rand_inputs(N=9, n=2, seed=1):
    g = torch.Generator().manual_seed(seed)
    planes = torch.rand(n, 12, N, N, generator=g)
    planes[:, 0] = 1.0
    planes[:, 6] = 0.0
    globs = torch.rand(n, 5, generator=g)
    return planes, globs


# --- EMA ---------------------------------------------------------------------

def test_ema_tracks_weights():
    net = small_net()
    ema = EMA(net, decay=0.5)
    sd0 = {k: v.clone() for k, v in net.state_dict().items()}
    with torch.no_grad():
        for p in net.parameters():
            p.add_(1.0)
    ema.update(net)
    for k, v in ema.state_dict().items():
        if v.is_floating_point():
            assert torch.allclose(v, sd0[k] * 0.5 + (sd0[k] + 1.0) * 0.5,
                                  atol=1e-6), k


def test_ema_export_roundtrip(tmp_path):
    net = small_net(use_bn=True)
    net.train()
    planes, globs = rand_inputs()
    net(planes, globs)  # populate BN stats
    ema = EMA(net, decay=0.9)
    ema.update(net)
    ema_model = GoNet(F=8, B=3, P=4, V=4, H=8, use_bn=True)
    ema_model.load_state_dict(ema.state_dict())
    p = tmp_path / "ema.gtnn"
    save_gtnn(p, ema_model)
    inf = load_gtnn(p)
    inf.eval()
    with torch.no_grad():
        out = inf(planes, globs)
    assert out["policy_logits"].shape == (2, 82)
    assert torch.isfinite(out["policy_logits"]).all()


# --- grow-from / remap ---------------------------------------------------------

def _assert_grown_equals_small(small, big):
    small.eval(); big.eval()
    planes, globs = rand_inputs()
    with torch.no_grad():
        o1 = small(planes, globs)
        o2 = big(planes, globs)
    for k in o1:
        assert torch.allclose(o1[k], o2[k], atol=1e-5), (k, (o1[k] - o2[k]).abs().max())


@pytest.mark.parametrize("use_bn", [False, True])
def test_grow_from_copies_and_preserves_outputs(use_bn):
    small = small_net(F=8, B=3, use_bn=use_bn, seed=3)
    if use_bn:
        small.train()
        for i in range(3):
            small(*rand_inputs(seed=i))
        small.eval()
    big = GoNet(F=12, B=5, P=4, V=4, H=8, use_bn=use_bn)
    sd = remap_state_dict(small.state_dict(), big)
    big.load_state_dict(sd)
    _assert_grown_equals_small(small, big)

    # spot-check copied tensors
    Fs = 8
    assert torch.equal(sd["blocks.0.conv1.conv.weight"][:Fs, :Fs],
                       small.state_dict()["blocks.0.conv1.conv.weight"])
    assert torch.equal(sd["trunk_glin.weight"][:Fs],
                       small.state_dict()["trunk_glin.weight"])
    # new residual blocks are zeroed on the conv2 branch
    assert sd["blocks.4.conv2.conv.weight"].abs().max() == 0
    assert sd["blocks.4.conv2.conv.bias"].abs().max() == 0
    # new channels produce zero activations: conv2 new-out rows are zero
    assert sd["blocks.0.conv2.conv.weight"][Fs:].abs().max() == 0


def test_grow_from_shrink_loads():
    big = small_net(F=12, B=5, seed=4)
    small = GoNet(F=8, B=3, P=4, V=4, H=8, use_bn=False)
    sd = remap_state_dict(big.state_dict(), small)
    small.load_state_dict(sd)  # must not raise


def test_train_grow_from_cli(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    write_synthetic_gtd1(data / "s_9_0.gtd", N=9, n_records=120, seed=0)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(TRAINER_DIR)
    py = sys.executable
    ck = tmp_path / "ck.pt"
    out1 = tmp_path / "r1"
    r = subprocess.run(
        [py, "-m", "gontrain_trainer.train", "--data", str(data), "--size", "9",
         "--F", "8", "--B", "3", "--P", "4", "--V", "4", "--H", "8",
         "--batch", "16", "--steps", "4", "--lr", "1e-3", "--workers", "0",
         "--out", str(out1), "--export", str(tmp_path / "a.gtnn")],
        capture_output=True, text=True, env=env, timeout=600)
    assert r.returncode == 0, r.stderr + r.stdout
    # grow the checkpoint to a bigger net
    out2 = tmp_path / "r2"
    r = subprocess.run(
        [py, "-m", "gontrain_trainer.train", "--data", str(data), "--size", "9",
         "--F", "12", "--B", "5", "--P", "4", "--V", "4", "--H", "8",
         "--batch", "16", "--steps", "4", "--lr", "1e-3", "--workers", "0",
         "--grow-from", str(out1 / "ckpt_last.pt"),
         "--out", str(out2), "--export", str(tmp_path / "b.gtnn")],
        capture_output=True, text=True, env=env, timeout=600)
    assert r.returncode == 0, r.stderr + r.stdout
    assert "grown from" in r.stdout
    m = load_gtnn(tmp_path / "b.gtnn")
    assert (m.F, m.B) == (12, 5)


# --- GTD1 v2 -------------------------------------------------------------------

def test_gtd1_v2_roundtrip(tmp_path):
    N = 9
    path = tmp_path / "v2_9_0.gtd"
    with GTD1Writer(path, N, version=2) as w:
        for i in range(3):
            planes = np.zeros((12, N, N), dtype=np.float32)
            planes[0] = 1.0
            pol = np.zeros(N * N + 1, dtype=np.float32)
            pol[i] = 1.0
            own = np.zeros(N * N, dtype=np.int8)
            w.write(planes, [0.5] * 5, pol, 1.0, 4.0, own, 1.0,
                    q_value=0.3, q_score=1.5)
    f = GTD1File(path)
    assert f.version == 2
    rec = f.record(1)
    assert float(rec["q_value"]) == pytest.approx(0.3)
    assert float(rec["q_score"]) == pytest.approx(1.5)

    ds = GTD1Dataset(tmp_path, N, window=10)
    assert len(ds) == 3
    item = ds[0]
    assert item["q_value"].item() == pytest.approx(0.3)
    assert item["q_score"].item() == pytest.approx(1.5)


def test_gtd1_v1_gives_nan_q(tmp_path):
    write_synthetic_gtd1(tmp_path / "v1_9_0.gtd", N=9, n_records=5, seed=0)
    ds = GTD1Dataset(tmp_path, 9, window=10)
    item = ds[0]
    assert not torch.isfinite(item["q_value"])
    assert not torch.isfinite(item["q_score"])


def test_mixed_v1_v2_dataset(tmp_path):
    write_synthetic_gtd1(tmp_path / "a_9_0.gtd", N=9, n_records=5, seed=0)
    path = tmp_path / "b_9_0.gtd"
    with GTD1Writer(path, 9, version=2) as w:
        for i in range(5):
            planes = np.zeros((12, 9, 9), dtype=np.float32)
            planes[0] = 1.0
            pol = np.zeros(82, dtype=np.float32); pol[0] = 1.0
            w.write(planes, [0.5] * 5, pol, -1.0, -3.0,
                    np.zeros(81, dtype=np.int8), 1.0, q_value=-0.5, q_score=-2.0)
    ds = GTD1Dataset(tmp_path, 9, window=20)
    assert len(ds) == 10
    # files ordered by name: a_* (v1) first, b_* (v2) second; window covers all
    assert not torch.isfinite(ds[0]["q_value"])
    assert torch.isfinite(ds[9]["q_value"])


# --- anchors.tsv parser + elo_report ------------------------------------------

def _write_tsv(path: Path, header: str, rows: list[str]):
    path.write_text(header + "\n" + "\n".join(rows) + "\n")


def test_read_anchors(tmp_path):
    p = tmp_path / "anchors.tsv"
    _write_tsv(p,
               "gen\tnet\topponent\tgames\tW\tL\tscore\telo\tci95\tdate",
               ["1\tnet1.gtnn\tgnugo-l10\t200\t150\t50\t75.0\t350.2\t40.1\t2026-11-28",
                "1\tnet1.gtnn\tgontrain-b4c32.gtnn\t100\t40\t60\t40.0\t-85.0\t30.0\t2026-11-28",
                "bad\trow"])
    rows = elo_report.read_anchors(p)
    assert len(rows) == 2
    assert rows[0]["opponent"] == "gnugo-l10"
    assert rows[0]["games"] == 200 and rows[0]["W"] == 150
    assert rows[0]["elo"] == pytest.approx(350.2)
    assert rows[1]["net"] == "net1.gtnn"


def test_elo_report_synthetic(tmp_path):
    root = tmp_path / "root"
    (root / "docs").mkdir(parents=True)
    _write_tsv(root / "elo.tsv",
               "gen\tnet\tgames\tscore\telo_vs_prev\tcumulative_elo\telo_ci95\tdate\tpromoted",
               ["1\tnet1.gtnn\t400\t55.0\t30.1\t30.1\t25.0\t2026-11-28\t1",
                "2\tcand_2.gtnn\t400\t52.0\t14.0\t44.1\t24.0\t2026-11-28\t0"])
    _write_tsv(root / "anchors.tsv",
               "gen\tnet\topponent\tgames\tW\tL\tscore\telo\tci95\tdate",
               ["1\tnet1.gtnn\tgnugo-l10\t200\t150\t50\t75.0\t350.2\t40.1\t2026-11-28"])
    sys.argv = ["elo_report.py", "--root", str(root)]
    elo_report.main()
    md = (root / "docs" / "ELO.md").read_text()
    assert "net1.gtnn" in md and "gnugo-l10" in md and "44.1" in md
