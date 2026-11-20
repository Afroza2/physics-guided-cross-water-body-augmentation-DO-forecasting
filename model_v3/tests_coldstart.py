"""CPU checks for --zero-shot, --target-history-days and --mendota-day (2026-11-20).

    python model_v3/tests_coldstart.py

1. zero_shot_blank: no target DO remains before the cut, and every input day of every test window
   (windows from the real panel builder + apply_test_period, protocol --test-days 365) is on or
   after the cut, so the blanking never touches a test input or label.
2. history_keep: DO labels before the test cut span at most N days (+ lookback inputs).
3. --mendota-day lst loads the LST HF file; default still loads the reference file.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as D
import run as R

DD = Path(__file__).resolve().parents[1] / "data" / "all_wq_v3"
TEST_DAYS, HORIZONS = 365, [1, 3, 5, 7, 14]


class _Args:  # the BASE flags the lab batch uses
    impute, missing, window, target_mode, horizons_list = "linear", "d9", "days", "point", HORIZONS


def load(name, start):
    df, scol, _ = R.TARGET_LOADERS[name](DD)
    if start:
        df = df[df["datetime"] >= pd.Timestamp(start, tz=df["datetime"].dt.tz)].reset_index(drop=True)
    return df, scol


def check_zero_shot(name, start=None):
    df, scol = load(name, start)
    first, cutoff = R.test_period_bounds(df, scol, _Args, TEST_DAYS)
    zs, cut, n_hidden = R.zero_shot_blank(df, first, D.LOOKBACK)
    assert zs.loc[zs["datetime"] < cut, "do"].notna().sum() == 0
    first2, cutoff2 = R.test_period_bounds(zs, scol, _Args, TEST_DAYS)   # test period unchanged by blanking
    assert (first2, cutoff2) == (first, cutoff), (name, first, first2, cutoff, cutoff2)
    pre = zs[(zs["datetime"] < R._as_df_tz(first, zs)) & zs["do"].notna()]
    span = (pre["datetime"].max() - pre["datetime"].min()).days + 1 if len(pre) else 0
    assert span <= D.LOOKBACK - 1
    print(f"OK zero-shot {name}: hid {n_hidden} DO readings before {cut.date()}; test windows from "
          f"{pd.Timestamp(first).date()} unchanged; pre-test DO left = {len(pre)} rows over {span} d (lookback inputs only)")


def check_history(name, n_days, start=None):
    df, scol = load(name, start)
    first, cutoff = R.test_period_bounds(df, scol, _Args, TEST_DAYS)
    h, h_start = R.history_keep(df, cutoff, D.LOOKBACK, n_days)
    assert h["datetime"].min() >= h_start
    first2, cutoff2 = R.test_period_bounds(h, scol, _Args, TEST_DAYS)
    assert (first2, cutoff2) == (first, cutoff), (name, first, first2)
    lab = h[(h["datetime"] >= h_start + pd.Timedelta(days=D.LOOKBACK)) & (h["datetime"] <= R._as_df_tz(cutoff, h)) & h["do"].notna()]
    print(f"OK history {name} N={n_days}: rows from {h_start.date()}; test period unchanged; "
          f"{len(lab)} DO label rows in the last {n_days} d before the cutoff {pd.Timestamp(cutoff).date()}")


def check_mendota_day():
    ref, _, _ = R.load_mendota(DD)
    R.MENDOTA_DAY = "lst"
    try:
        lst, _, _ = R.load_mendota(DD)
    finally:
        R.MENDOTA_DAY = "utc"
    again, _, _ = R.load_mendota(DD)
    assert ref.equals(again)
    j = pd.concat([ref.set_index("datetime")["do"], lst.set_index("datetime")["do"]], axis=1, keys=["utc", "lst"]).dropna()
    assert (j.utc - j.lst).abs().max() > 0
    print(f"OK mendota-day: default reloads identically; lst differs on {(j.utc != j.lst).mean():.1%} of {len(j)} shared DO days")


def check_zero_shot_device():
    """Runs the real zero-shot path end to end (smoke roster, 1 epoch) on R.DEVICE: CUDA when available
    (lab PC), else CPU. Regression test for the 2026-11-20 crash: the zero-shot model was never moved to
    the device, so the test forward mixed cuda inputs with cpu weights."""
    import subprocess
    import tempfile
    repo = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repo / "scripts"))
    import run_local_gpu as G
    with tempfile.TemporaryDirectory() as tmp:
        cmd = [sys.executable, "-u", str(repo / "model_v3/run.py"), *f"{G.BASE} {G.ARMS['C_zero_shot']}".split(),
               "--smoke", "--max-epochs-p1", "1", "--max-epochs-p2", "1", "--seed", "1", "--out-dir", tmp, "--out-name", "zs.csv"]
        r = subprocess.run(cmd, cwd=repo, capture_output=True, text=True)
        log = r.stdout + r.stderr
        assert r.returncode == 0, log[-3000:]
        assert f"Device: {R.DEVICE.type}" in log and "phase 2 skipped" in log
        assert (Path(tmp) / "preds" / "zs_Mendota.csv").exists()
    print(f"OK zero-shot end to end on {R.DEVICE.type}: phase 2 skipped, model on the test device, preds written")


if __name__ == "__main__":
    check_zero_shot_device()
    check_zero_shot("Mendota", "2016-01-01")
    check_zero_shot("GA")
    check_zero_shot("Ohio")
    for n in (30, 90):
        check_history("Mendota", n, "2016-01-01")
        check_history("GA", n)
    check_mendota_day()
    print("all cold-start checks passed")
