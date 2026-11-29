

def test_window_only_opens_needed_files(tmp_path):
    import numpy as np, os, time
    from gontrain_trainer.data import GTD1Writer, GTD1Dataset
    from gontrain_trainer.prune import prune
    N = 9
    for k in range(5):
        w = GTD1Writer(tmp_path / f"f{k}.gtd", N, 12, 5)
        for _ in range(10):
            w.write(np.zeros((12, N, N), np.uint8), np.zeros(5, np.float32),
                    np.full(N * N + 1, 1.0 / (N * N + 1), np.float32), 0, 0.0,
                    np.zeros(N * N, np.int8), 1.0)
        w.close()
        os.utime(tmp_path / f"f{k}.gtd", (1000 + k, 1000 + k))
    ds = GTD1Dataset(tmp_path, N, window=25, augment=False)
    assert len(ds) == 25 and len(ds.files) == 3
    ds[0]; ds[24]
    assert prune(tmp_path, tmp_path / "old", 20) == 3
    assert sorted(p.name for p in tmp_path.glob("*.gtd")) == ["f3.gtd", "f4.gtd"]
