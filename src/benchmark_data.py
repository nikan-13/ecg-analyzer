"""Extract descriptors from the same filtered 100 Hz recordings used by the CNN."""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from src.preprocessing import load_config

DATA = Path("data/processed")
OUT = Path("results/comparison")
LABELS = ["NORM", "MI", "STTC", "CD", "HYP"]


def dataset():
    db = pd.read_csv("data/raw/ptbxl/ptbxl_database.csv")
    folds = np.load(DATA / "folds.npy")
    y = np.load(DATA / "y.npy").astype(int)
    assert np.array_equal(folds, db.strat_fold)
    assert db.groupby("patient_id").strat_fold.nunique().max() == 1
    assert y.shape == (len(db), 5)
    return db, folds, y


def extract(x):
    # A common peak train from multilead slope energy; RR values are estimates.
    diff = np.diff(x, axis=2)
    energy = np.mean(diff**2, axis=1)
    rhythm = []
    for row in energy:
        smooth = np.convolve(row, np.ones(7) / 7, mode="same")
        peaks = find_peaks(smooth, distance=27, prominence=np.std(smooth) * 0.7)[0]
        rr = np.diff(peaks) / 100
        if len(rr) >= 2:
            rhythm.append([60 / rr.mean(), rr.mean(), rr.std()])
        else:
            rhythm.append([np.nan] * 3)
    features = dict(zip(["ЧСС", "RR", "SDRR"], np.array(rhythm).T))
    power = np.abs(np.fft.rfft(x, axis=2)) ** 2
    total = power.sum(2).clip(1e-10)
    for k, lead in enumerate(load_config()["signal"]["lead_names"]):
        for name, value in [
            ("Размах", np.ptp(x[:, k], axis=1)),
            ("SD наклона", diff[:, k].std(1)),
            ("Асимметрия", (x[:, k] ** 3).mean(1)),
            ("1–5 Гц", power[:, k, 10:50].sum(1) / total[:, k]),
            ("5–15 Гц", power[:, k, 50:150].sum(1) / total[:, k]),
        ]:
            features[f"{name} · {lead}"] = value
    return pd.DataFrame(features)


def main():
    import torch
    from src.predict import load_model

    torch.set_num_threads(4)
    db, folds, y = dataset()
    x = np.load(DATA / "X.npy", mmap_mode="r")
    assert x.shape == (len(db), 12, 1000)
    OUT.mkdir(exist_ok=True, parents=True)
    table = pd.concat(
        [extract(x[i : i + 256]) for i in range(0, len(x), 256)], ignore_index=True
    )
    table.to_pickle(DATA / "features.pkl")
    print(table.shape, table.isna().sum().sum(), flush=True)
    from time import perf_counter

    model = load_model()
    with torch.inference_mode():
        for f in (9, 10):
            data = torch.from_numpy(x[folds == f])
            start = perf_counter()
            prob = torch.cat([model(b).sigmoid() for b in data.split(64)]).numpy()
            np.savez(DATA / f"cnn{f}.npz", prob=prob, seconds=perf_counter() - start)
    print("CNN ready")


if __name__ == "__main__":
    main()
