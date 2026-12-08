"""Memory: comparison at matched false-detection rates with the current Encompassing RCRT (post hoc).

Specification: matched-fwl-plan-20261117.md (committed and reviewed before running). It repeats the design of the
matched-rate comparison of matched_power.py (#207), which was computed with the earlier RCRT, using the current block-local
nested FWL slope of encompassing_rcrt.py and the simpler diagnostics of the current manuscript, plus two high-pass baselines.

Reads the primary store read-only; never sends, never writes to the store, never changes existing result JSON, the primary
diagnoses or rules. The output path is written once (an existing file stops the run).

WSL:
  heavy-run --mem 2 --name memory-matched-fwl --detach -- uv run --frozen --extra pilot python papers/memory/experiments/matched_fwl.py run
  ... matched_fwl.py selftest       fixed-case checks of the scores, writes nothing
  ... matched_fwl.py run --trial      3 repetitions of each sample, prints the time per repetition only, writes nothing
  ... matched_fwl.py run --reps 500   the reduction the specification allows, fixed before any result is seen
  ... matched_fwl.py extra            matched-fwl-extra-plan-20261124.md: the saved thresholds applied to four further coarse
                                      rules (week-mean midpoint, every-7 and two convex combinations) on a new evaluation sample
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib.util
import json
import math
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SPEC = "matched-fwl-plan-20261117.md"
OUT = HERE.parent / "results" / "matched-fwl-20261117.json"
SEED_CAL, SEED_EVAL = 20261171, 20261172
SPEC_EXTRA = "matched-fwl-extra-plan-20261124.md"
OUT_EXTRA = HERE.parent / "results" / "matched-fwl-extra-20261124.json"
SEED_EXTRA = 20261173
BUDGET_SECONDS = 7200
BOOT = 1000
ALPHA = 0.05
NOISES = (2, 8)

_s = importlib.util.spec_from_file_location("enc_matched", HERE / "encompassing_rcrt.py")
enc = importlib.util.module_from_spec(_s)
_s.loader.exec_module(enc)
L, SERIES, CANON = enc.L, enc.SERIES, enc.CANON

DIAG = ("RCRT", "RES", "RES-all", "CD+", "RW", "HP", "DC", "VR", "MAE")
NULL_W = ("week_iso", "week_phase_0", "week_phase_1", "week_phase_2", "week_phase_3", "week_phase_4",
          "month_end", "month_mean", "year_trend")
OUTSIDE = ("week_close_hold", "week_mean_hold", "week_spline", "month_close_hold", "month_spline")
EXTRA = ("week_mean_mid_interp", "every7_interp", "week_combo_iso_mean", "week_combo_phase0_2")
LAMBDAS = (0.1, 0.2, 0.3, 0.5, 0.75)
MIX_BASES = ("week_iso", "month_end")
PS = (0.1, 0.3, 0.5)
ALT = ("daily",) + tuple(f"mix|{u}|{lam}" for u in MIX_BASES for lam in LAMBDAS) + tuple(f"partial|{p}" for p in PS)
EVAL_TYPES = NULL_W + OUTSIDE + ALT
LOW = -1e300
Q5 = [0, 5, 10, 15, 20]
_O5 = np.vstack([np.ones(5), np.array([-10, -5, 0, 5, 10.0])]).T
P5 = np.eye(5) - _O5 @ np.linalg.pinv(_O5)


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def role(typ: str) -> str:
    return "null_in_family" if typ in NULL_W else "outside_family" if typ in OUTSIDE else "alternative"


def wilson(k: int, n: int) -> list[float]:
    return enc.wilson(k, n)


def rate(bits) -> dict:
    bits = np.asarray(bits, bool)
    k, n = int(bits.sum()), len(bits)
    return {"rate": k / n, "k": k, "n": n, "wilson95": wilson(k, n)}


def paired(a, b) -> list:
    """detection-rate difference a - b on the same samples with the Wald interval of paired proportions (McNemar form)."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    n = len(a)
    n10, n01 = int((a & ~b).sum()), int((~a & b).sum())
    d = (n10 - n01) / n
    se = math.sqrt(max(n10 + n01 - (n10 - n01) ** 2 / n, 0.0)) / n
    return [d, d - 1.959963984540054 * se, d + 1.959963984540054 * se, n10, n01]


# ------------------------------------------------------------ reference series and responders
# The responder definitions are those of encompassing_rcrt.cmd_calibrate (the calibration of the manuscript), restricted to
# the types used here.

def load_data():
    enc.frozen.check_fixed(CANON)
    d = json.loads((CANON / "daily4.json").read_text())
    days = d["days"]
    n = len(days)
    ix = np.arange(n, dtype=float)
    yr = np.array([x[:4] for x in days])
    mo = np.array([x[:7] for x in days])
    wk = np.array(["%d-%02d" % dt.date.fromisoformat(x).isocalendar()[:2] for x in days])
    mend = np.array([i for i in range(n) if i == n - 1 or mo[i + 1] != mo[i]])
    wend = np.array([i for i in range(n) if i == n - 1 or wk[i + 1] != wk[i]])

    def hold(groups, arr, how):
        z = np.empty(n)
        for g in np.unique(groups):
            m = groups == g
            z[m] = arr[m][-1] if how == "close" else arr[m].mean()
        return z

    y = {k: np.asarray(d[k], float) for k in SERIES}
    resp = {}
    for k, yk in y.items():
        r = {"daily": yk, "year_mean": hold(yr, yk, "mean")}
        yt = np.empty(n)
        for v in np.unique(yr):
            m = yr == v
            yt[m] = np.polyval(np.polyfit(ix[m], yk[m], 1), ix[m]) if m.sum() > 2 else yk[m].mean()
        r["year_trend"] = yt
        r["month_end"] = np.interp(ix, mend, yk[mend])
        r["month_mean"] = hold(mo, yk, "mean")
        r["month_close_hold"] = hold(mo, yk, "close")
        r["month_spline"] = enc.natural_spline(ix, mend.astype(float), yk[mend])
        r["week_iso"] = np.interp(ix, wend, yk[wend])
        for p in range(5):
            kn = np.arange(p, n, 5)
            r[f"week_phase_{p}"] = np.interp(ix, kn, yk[kn])
        r["week_close_hold"] = hold(wk, yk, "close")
        r["week_mean_hold"] = hold(wk, yk, "mean")
        r["week_spline"] = enc.natural_spline(ix, wend.astype(float), yk[wend])
        # further coarse rules of the calibration (encompassing_rcrt.cmd_calibrate), deterministic: they draw no random numbers
        wstart = np.concatenate([[0], wend[:-1] + 1])
        mids = (wstart + wend) / 2.0
        means = np.array([yk[a:b + 1].mean() for a, b in zip(wstart, wend)])
        r["week_mean_mid_interp"] = np.interp(ix, mids, means)
        r["every7_interp"] = np.interp(ix, np.arange(0, n, 7), yk[np.arange(0, n, 7)])
        r["week_combo_iso_mean"] = 0.5 * r["week_iso"] + 0.5 * r["week_mean_hold"]
        r["week_combo_phase0_2"] = 0.5 * r["week_phase_0"] + 0.5 * r["week_phase_2"]
        resp[k] = r
    return days, y, resp


def draw_blocks(days, rng):
    """60 non-overlapping pre-boundary blocks, as encompassing_rcrt.cmd_calibrate.draw_blocks(frozen.PRE)."""
    a, b, nb = enc.frozen.PRE
    elig = [i for i in range(enc.SHIFT + 10, len(days) - L - 10) if a <= days[i] and days[i + L - 1] <= b]
    for _ in range(200):
        got = []
        for i in rng.permutation(elig):
            if all(abs(int(i) - j) >= L for j in got):
                got.append(int(i))
                if len(got) == nb:
                    return sorted(got)
    raise RuntimeError("cannot fit the blocks")


def base_of(resp_k, yk, I, typ, masks):
    if typ == "daily":
        return yk[I]
    if typ.startswith("mix|"):
        _, u, lam = typ.split("|")
        lam = float(lam)
        return (1 - lam) * resp_k[u][I] + lam * yk[I]
    if typ.startswith("partial|"):
        return np.where(masks[typ.split("|")[1]], yk[I], resp_k["month_end"][I])
    return resp_k[typ][I]


# ------------------------------------------------------------ scores (larger = more evidence above weekly)

def lower(num, den):
    with np.errstate(divide="ignore", invalid="ignore"):
        v = np.where(den > 1e-12, num / den, np.nan)
    out = np.nanpercentile(v, 2.5, axis=1)
    return np.where(np.isfinite(out), out, LOW)


def corr_lower(ry, ra, W):
    """2.5th bootstrap percentile of the pooled uncentred correlation of ra (C, n, m) with ry (n, m), as in the calibration."""
    den = np.sqrt(np.maximum(((ra ** 2).sum(2) @ W.T) * ((ry ** 2).sum(1) @ W.T)[None, :], 0.0))
    return lower(np.einsum("nl,cnl->cn", ry, ra) @ W.T, den)


def fast(Z):
    """high-pass component: deviation from the centred 5-observation moving average, positions 2..18 of the block."""
    m5 = sum(Z[..., j:j + 17] for j in range(5)) / 5
    return Z[..., 2:19] - m5


def scores(yk, I, dates, W, A, resp_k):
    """scores of all diagnostics for a batch A (C, n, L) of complete answer matrices, and the frozen sequential labels."""
    mask = np.ones(I.shape, dtype=bool)
    ym, ry, syy, _ = enc.precompute_encompassing(yk[I], I, dates, mask)
    Y = yk[I]
    C = A.shape[0]
    out = {}
    # frozen gate (level, Y, M, W lower bounds) and the single-tier RCRT score
    am = A.mean(2)
    ws = W.sum(1)
    my = (W @ ym) / ws
    syy0 = (W @ (ym ** 2)) / ws - my ** 2
    ma = (am @ W.T) / ws[None, :]
    sya0 = ((ym[None, :] * am) @ W.T) / ws[None, :] - my[None, :] * ma
    lows = {"level": lower(sya0, np.broadcast_to(syy0[None, :], sya0.shape))}
    for t in ("Y", "M", "W"):
        lows[t] = lower(enc.residual_cross(ry[t], A) @ W.T, np.broadcast_to((syy[t] @ W.T)[None, :], (C, W.shape[0])))
    frozen_w = (lows["level"] > 0) & (lows["Y"] > 0) & (lows["M"] > 0) & (lows["W"] > 0)
    out["RCRT"] = lows["W"]
    # residual correlations against representative and all nine weekly yardsticks
    res = np.full(C, np.inf)
    for u in ("week_iso", "week_mean_hold"):
        U = resp_k[u][I]
        res = np.minimum(res, corr_lower(Y - U, A - U[None], W))
    out["RES"] = res
    Uall = enc.precompute_weekly_yardsticks(Y, I, dates, mask)
    res_all = np.full(C, np.inf)
    for ui in range(Uall.shape[0]):
        U = Uall[ui]
        res_all = np.minimum(res_all, corr_lower(Y - U, A - U[None], W))
    out["RES-all"] = res_all
    # five-point detrended correlation and within-year residual correlation
    out["CD+"] = corr_lower(Y[:, Q5] @ P5, A[:, :, Q5] @ P5, W)
    yrm = resp_k["year_mean"][I]
    out["RW"] = corr_lower(Y - yrm, A - yrm[None], W)
    # high-pass baselines: slope of the high-pass answer on the high-pass reference, and correlation of daily changes
    fy, fa = fast(Y), fast(A)
    out["HP"] = lower(np.einsum("nl,cnl->cn", fy, fa) @ W.T, np.broadcast_to(((fy ** 2).sum(1) @ W.T)[None, :], (C, W.shape[0])))
    out["DC"] = corr_lower(np.diff(Y, axis=1), np.diff(A, axis=2), W)
    # fast-variance ratio (#207 definition, point estimate) and minus the mean absolute error
    ca = fa - fa.mean(2, keepdims=True)
    cy = fy - fy.mean(1, keepdims=True)
    out["VR"] = (ca ** 2).sum((1, 2)) / float((cy ** 2).sum())
    out["MAE"] = -np.abs(A - Y[None]).mean((1, 2))
    return out, frozen_w


# ------------------------------------------------------------ run

class Clock:
    def __init__(self, total, trial):
        self.t0 = time.monotonic()
        self.total = total
        self.trial = trial

    def over(self):
        return time.monotonic() - self.t0 > BUDGET_SECONDS

    def tick(self, i):
        el = time.monotonic() - self.t0
        if self.trial or (i + 1) % 50 == 0:
            print(f"{i + 1}/{self.total} elapsed {el:.0f}s per-rep {el / (i + 1):.2f}s projected {el / (i + 1) * self.total:.0f}s", flush=True)


def sample(days, y, resp, rng, types, reps, clock, offset, collect):
    """one sample (calibration or evaluation): reps repetitions, each with fresh blocks, weights, masks and noise."""
    for i in range(reps):
        if clock.over():
            return f"budget exceeded after {i} repetitions"
        starts = draw_blocks(days, rng)
        I = np.array(starts)[:, None] + np.arange(L)[None, :]
        dates = [[days[j] for j in row] for row in I]
        W = enc.boot_weights(rng, len(I), BOOT)
        masks = {str(p): rng.random(I.shape) < p for p in PS}
        for k in SERIES:
            combos = [(t, nz) for t in types for nz in NOISES]
            A = np.empty((len(combos), len(I), L))
            for c, (t, nz) in enumerate(combos):
                base = base_of(resp[k], y[k], I, t, masks)
                A[c] = base + rng.normal(0, nz / 100, base.shape)
            s, fw = scores(y[k], I, dates, W, A, resp[k])
            for c, (t, nz) in enumerate(combos):
                collect(f"{k}|{t}|noise{nz}", {d: float(s[d][c]) for d in DIAG}, bool(fw[c]))
        clock.tick(offset + i)
    return None


def run(reps, trial):
    if OUT.exists() and not trial:
        raise FileExistsError(OUT)
    days, y, resp = load_data()
    before = {f: sha(CANON / f) for f in ("daily4.json", "truth.json")}
    clock = Clock(2 * reps, trial)
    cal = {}
    stopped = sample(days, y, resp, np.random.default_rng(SEED_CAL), NULL_W, reps, clock, 0,
                     lambda key, s, fw: cal.setdefault(key, []).append(s))
    thr = None
    if stopped is None:
        thr = {}
        for d in DIAG:
            q = {key: float(np.quantile([v[d] for v in vs], 1 - ALPHA)) for key, vs in cal.items()}
            arg = max(q, key=q.get)
            thr[d] = {"threshold": q[arg], "condition": arg}
    bits = {}
    if thr is not None:
        def collect(key, s, fw):
            b = bits.setdefault(key, {"frozen_W": []} | {d: [] for d in DIAG})
            b["frozen_W"].append(fw)
            for d in DIAG:
                b[d].append(s[d] > thr[d]["threshold"])
        stopped = sample(days, y, resp, np.random.default_rng(SEED_EVAL), EVAL_TYPES, reps, clock, reps, collect)
    if stopped is None and clock.over():
        stopped = "budget exceeded before the last repetition finished"
    if trial:
        print("trial finished; nothing written", flush=True)
        return
    res = {"spec": SPEC, "post_hoc": True, "replaces_primary": False, "reps": reps, "reps_specified": 1000, "bootstrap_reps": BOOT,
           "alpha": ALPHA, "noise_bp": list(NOISES), "seeds": {"calibration": SEED_CAL, "evaluation": SEED_EVAL},
           "diagnostics": list(DIAG), "null_types": list(NULL_W), "outside_types": list(OUTSIDE), "alternative_types": list(ALT),
           "script_sha256": sha(Path(__file__)), "scoring_code_sha256": sha(HERE / "encompassing_rcrt.py"),
           "input_sha256": before, "numpy": np.__version__, "computed_utc": dt.datetime.now(dt.UTC).isoformat(),
           "completed": stopped is None, "stopped_reason": stopped, "thresholds": thr}
    if stopped is None:
        res |= summarize(bits)
    if {f: sha(CANON / f) for f in before} != before:
        raise ValueError("store changed during the computation")
    res["elapsed_seconds"] = time.monotonic() - clock.t0
    with OUT.open("x") as f:   # exclusive creation: an existing result is never overwritten
        f.write(json.dumps(res, indent=1, allow_nan=False) + "\n")
    print("completed" if stopped is None else "stopped", res["elapsed_seconds"], flush=True)


def run_extra(reps):
    """the thresholds saved in matched-fwl-20261117.json, unchanged, applied to the EXTRA rules on a new evaluation sample."""
    if OUT_EXTRA.exists():
        raise FileExistsError(OUT_EXTRA)
    saved = json.loads(OUT.read_text())
    assert saved["completed"] and saved["diagnostics"] == list(DIAG)
    thr = saved["thresholds"]
    days, y, resp = load_data()
    before = {f: sha(CANON / f) for f in ("daily4.json", "truth.json")}
    clock = Clock(reps, False)
    bits = {}

    def collect(key, s, fw):
        b = bits.setdefault(key, {"frozen_W": []} | {d: [] for d in DIAG})
        b["frozen_W"].append(fw)
        for d in DIAG:
            b[d].append(s[d] > thr[d]["threshold"])
    stopped = sample(days, y, resp, np.random.default_rng(SEED_EXTRA), EXTRA, reps, clock, 0, collect)
    cells = {key: {d: rate(b[d]) for d in DIAG + ("frozen_W",)} for key, b in bits.items()} if stopped is None else {}
    summary = {}
    if stopped is None:
        assert len(cells) == len(EXTRA) * len(SERIES) * len(NOISES)
        for d in DIAG + ("frozen_W",):
            arg = max(cells, key=lambda c: cells[c][d]["rate"])
            w = {c: cells[c][d]["wilson95"] for c in cells}
            above10 = sorted(c for c, v in w.items() if v[0] > 0.10)
            contains10 = sorted(c for c, v in w.items() if v[0] <= 0.10 < v[1])
            summary[d] = {"max": cells[arg][d] | {"condition": arg},
                          "conditions_lower_above_5pct": sorted(c for c, v in w.items() if v[0] > 0.05),
                          "conditions_lower_above_10pct": above10, "conditions_interval_contains_10pct": contains10,
                          "reading": "not_controlled" if above10 else "ambiguous" if contains10 else "controlled"}
    if {f: sha(CANON / f) for f in before} != before:
        raise ValueError("store changed during the computation")
    res = {"spec": SPEC_EXTRA, "post_hoc": True, "replaces_primary": False, "thresholds_from": OUT.name,
           "thresholds_sha256": sha(OUT), "reps": reps, "bootstrap_reps": BOOT, "noise_bp": list(NOISES), "seed": SEED_EXTRA,
           "diagnostics": list(DIAG), "extra_types": list(EXTRA), "script_sha256": sha(Path(__file__)),
           "scoring_code_sha256": sha(HERE / "encompassing_rcrt.py"), "input_sha256": before, "numpy": np.__version__,
           "computed_utc": dt.datetime.now(dt.UTC).isoformat(), "completed": stopped is None, "stopped_reason": stopped,
           "cells": cells, "summary": summary, "elapsed_seconds": time.monotonic() - clock.t0}
    with OUT_EXTRA.open("x") as f:   # exclusive creation
        f.write(json.dumps(res, indent=1, allow_nan=False) + "\n")
    print("completed" if stopped is None else "stopped", res["elapsed_seconds"], flush=True)


def summarize(bits):
    cells = {}
    for key, b in bits.items():
        typ = "|".join(key.split("|")[1:-1])
        e = {"role": role(typ), "frozen_W": rate(b["frozen_W"])} | {d: rate(b[d]) for d in DIAG}
        if role(typ) == "alternative":
            e["pairs_vs_RCRT"] = {d: paired(b["RCRT"], b[d]) for d in DIAG if d != "RCRT"}
        cells[key] = e
    groups = {"null_in_family": [c for c in cells if cells[c]["role"] == "null_in_family"],
              "outside_family": [c for c in cells if cells[c]["role"] == "outside_family"]}
    assert len(groups["null_in_family"]) == 72 and len(groups["outside_family"]) == 40
    summary = {}
    for g, keys in groups.items():
        summary[g] = {}
        for d in DIAG + ("frozen_W",):
            arg = max(keys, key=lambda c: cells[c][d]["rate"])
            w = {c: cells[c][d]["wilson95"] for c in keys}
            summary[g][d] = {"max": cells[arg][d] | {"condition": arg},
                             "conditions_lower_above_5pct": sorted(c for c, v in w.items() if v[0] > 0.05),
                             "conditions_lower_above_10pct": sorted(c for c, v in w.items() if v[0] > 0.10),
                             "conditions_interval_contains_10pct": sorted(c for c, v in w.items() if v[0] <= 0.10 < v[1])}
            if g == "outside_family":
                s = summary[g][d]
                s["reading"] = ("not_controlled" if s["conditions_lower_above_10pct"] else
                                "ambiguous" if s["conditions_interval_contains_10pct"] else "controlled")
    power = {}
    for k in SERIES:
        for nz in NOISES:
            c = cells[f"{k}|mix|week_iso|0.3|noise{nz}"]
            power[f"{k}|noise{nz}"] = {d: c[d]["rate"] for d in DIAG} | {"frozen_W": c["frozen_W"]["rate"],
                                                                         "pairs_vs_RCRT": c["pairs_vs_RCRT"]}
    return {"pair_format": ["RCRT minus other", "ci95_low", "ci95_high", "n10 (RCRT only)", "n01 (other only)"],
            "cells": cells, "summary": summary, "power_lambda03_week_iso": power}


def selftest():
    """Checks of the scoring on fixed cases (no comparison results): exact daily answers are detected by every correlation-type
    score and the frozen gate; an answer equal to a block-local weekly yardstick has a zero RCRT point slope (to rounding); RCRT agrees with
    the slope of encompassing_rcrt.fit_encompassing_single on the same weights."""
    days, y, resp = load_data()
    rng = np.random.default_rng(1)
    I = np.array(draw_blocks(days, rng))[:, None] + np.arange(L)[None, :]
    dates = [[days[j] for j in row] for row in I]
    W = enc.boot_weights(rng, len(I), BOOT)
    k = "US10Y"
    Y = y[k][I]
    U = enc.precompute_weekly_yardsticks(Y, I, dates, np.ones(I.shape, bool))[0]
    A = np.stack([Y, Y + rng.normal(0, 0.02, Y.shape), U])
    s, fw = scores(y[k], I, dates, W, A, resp[k])
    assert fw[0] and fw[1] and not fw[2]
    for d in ("RCRT", "RES", "RES-all", "CD+", "RW", "HP", "DC"):
        assert s[d][0] > 0 and s[d][1] > 0, d
    pt, bt, _, _ = enc.fit_encompassing_single(Y, I, dates, A[2], W)
    assert abs(pt["W"]) < 1e-8
    pt, bt, _, _ = enc.fit_encompassing_single(Y, I, dates, A[1], W)
    assert abs(enc.pct(bt["W"], 2.5) - s["RCRT"][1]) < 1e-9
    assert abs(s["MAE"][0]) < 1e-12 and abs(s["VR"][0] - 1) < 1e-12
    print("selftest ok", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "selftest", "extra"])
    ap.add_argument("--trial", action="store_true")
    ap.add_argument("--reps", type=int, default=1000, choices=[1000, 500])
    a = ap.parse_args()
    if a.cmd == "selftest":
        selftest()
    elif a.cmd == "extra":
        run_extra(a.reps)
    else:
        run(3 if a.trial else a.reps, a.trial)


if __name__ == "__main__":
    main()
