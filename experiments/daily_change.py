"""Memory: daily-change correlation of the deterministic coarse reconstructions and of every model cell (post hoc, #400).

Replaces the five-point detrended correlation in the coarse-reconstruction table (tab:rev_coarse) and in the full tier
profile table (tab:full_tiers) by the daily-change
correlation used in the calibration table: the uncentered correlation sum(dY dA) / sqrt(sum dY^2 sum dA^2) of changes between
adjacent days of each 21-day block, pooled over the 60 primary blocks and over pairs whose two answers are valid. Point
estimates only, as the other entries of those tables. Coarse reconstructions are those of revision_analyses.coarse_responses
(built on the whole series, without noise and without rounding). Model answers are read read-only from the primary store with
the parsers of the primary scoring, on the blocks the primary scoring keeps (at least 18 valid answers).

Never sends, never writes to the store; the output is created once.

WSL:
  uv run --frozen --extra pilot python papers/memory/experiments/daily_change.py
"""
from __future__ import annotations

import datetime as dt
import importlib.util
import json
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "results" / "daily-change-20261124.json"

_s = importlib.util.spec_from_file_location("rev_daily_change", HERE / "revision_analyses.py")
rev = importlib.util.module_from_spec(_s)
_s.loader.exec_module(rev)
enc = rev.enc


def daily_change_corr(A: np.ndarray, Y: np.ndarray) -> float | None:
    dy, da = np.diff(Y, axis=1), np.diff(A, axis=1)
    ok = np.isfinite(dy) & np.isfinite(da)
    den = float(np.sqrt((dy[ok] ** 2).sum() * (da[ok] ** 2).sum()))
    return float((dy[ok] * da[ok]).sum() / den) if den > 1e-12 else None


def main() -> None:
    if OUT.exists():
        raise FileExistsError(OUT)
    t0 = time.monotonic()
    d, days, pre, ipre, primary = rev.load()
    models = list(primary["models"])
    before = {f: enc.sha(enc.CANON / f) for f in ("daily4.json", "truth.json")}
    out = {"cells": {}, "real": {}}
    for k in enc.SERIES:
        yk = np.asarray(d[k], float)
        Y = yk[ipre]
        resp = rev.coarse_responses(days, yk)
        for name in rev.COARSE:
            out["cells"][f"{k}|{name}"] = daily_change_corr(resp[name][ipre], Y)
        for model in models:
            if primary["models"][model]["kind"] == "closed":
                ans = enc.frozen.closed_answers(enc.CANON, model)
            else:
                ans, _ = enc.frozen.open_answers(enc.CANON, model)
            A = np.array([[ans.get(f"{ds}|{k}|num", np.nan) for ds in b["dates"]] for b in pre], float)
            keep = (np.isfinite(A) & np.isfinite(Y)).sum(1) >= 18
            if int(keep.sum()) != primary["models"][model]["series"][k]["n_valid_blocks"]:
                raise ValueError(f"valid blocks differ from the primary scoring: {model} {k}")
            out["real"][f"{model}|{k}"] = {"dc": daily_change_corr(A[keep], Y[keep]), "valid_blocks": int(keep.sum()),
                                           "valid_pairs": int(np.isfinite(np.diff(A[keep], axis=1)).sum())}
    if {f: enc.sha(enc.CANON / f) for f in before} != before:
        raise ValueError("store changed during the computation")
    res = {"post_hoc": True, "issue": 400, "statistic": "uncentered correlation of adjacent-day changes, pooled over 60 primary blocks",
           "coarse_names": list(rev.COARSE), "models": models, "script_sha256": enc.sha(Path(__file__)),
           "input_sha256": before, "numpy": np.__version__, "computed_utc": dt.datetime.now(dt.UTC).isoformat(),
           "elapsed_seconds": time.monotonic() - t0} | out
    with OUT.open("x") as f:
        f.write(json.dumps(res, indent=1, allow_nan=False) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
