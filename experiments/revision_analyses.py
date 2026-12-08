"""Offline revision analyses 1-4 (spec: revision-plan-20261116.md).

Never sends queries, never rewrites frozen answers, primary rules or saved result JSONs.
Every result is written to a new JSON given by --output; an existing output is refused.

1 coarse  : deterministic coarse reconstructions vs exact daily (errors, 5-point rho, profile points)
2 anchor  : magnitude of slopes produced by the six anchor-only responses of critical_review.py
3 ablation: weekly-basis ablation (W-cal, W-cal+spl, W-phase, W-full) on the replayed calibration
            stream and on the 28 real-answer cells
4 rhokappa: residual correlation rho and amplitude ratio kappa per tier (slope = rho * kappa)
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib.util
import json
import math
import subprocess
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


enc = _load("rev_enc", "encompassing_rcrt.py")
crit = _load("rev_crit", "critical_review.py")
L = enc.L
VARIANTS = {"W-cal": (0, 1, 2), "W-cal+spl": (0, 1, 2, 3), "W-phase": (4, 5, 6, 7, 8), "W-full": tuple(range(9))}
PAIRS = (("W-cal", "W-cal+spl", "weekly_spline"), ("W-cal+spl", "W-full", "phase_5"),
         ("W-phase", "W-full", "calendar_3_and_spline"))
COARSE = ("year_mean", "year_trend", "month_end", "month_spline", "week_mean_hold", "week_iso", "week_spline", "daily")


def jsonable(x):
    if isinstance(x, dict):
        return {k: jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return None if not math.isfinite(float(x)) else float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def summary(v):
    v = np.asarray(v, float)
    return {"mean": float(v.mean()), "median": float(np.median(v)), "q025": float(np.quantile(v, .025)),
            "q975": float(np.quantile(v, .975)), "n": int(len(v))}


def rate(bits):
    bits = np.asarray(bits, bool)
    return {"count": int(bits.sum()), "n": int(len(bits)), "rate": float(bits.mean()), "wilson95": enc.wilson(int(bits.sum()), len(bits))}


def paired_wald(a, b):
    """Difference rate(b) - rate(a) on the same synthetic samples (McNemar-form Wald interval)."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    n = len(a)
    n10, n01 = int((b & ~a).sum()), int((a & ~b).sum())
    d = (n10 - n01) / n
    se = math.sqrt(max((n10 + n01) / n - d * d, 0.0) / n)
    lo, hi = d - 1.959963984540054 * se, d + 1.959963984540054 * se
    return {"diff": d, "wald95": [lo, hi], "b_only": n10, "a_only": n01, "n": n, "excludes_zero": bool(lo > 0 or hi < 0)}


# ---------------------------------------------------------------- projections per basis

def project(y_blocks, idx_blocks, dates_blocks, mask_blocks, A_blocks=None, variants=VARIANTS):
    """Block-local residuals of reference (and answers) for Y, M and each weekly variant.

    Returns ry, ra, syy, saa, rank per key in {"Y", "M", *variants}. Answers are projected with the
    same masked basis as the reference, so cross = sum(ry * a) equals sum(ry * ra).
    """
    n = len(y_blocks)
    keys = ("Y", "M", *variants)
    ry = {k: np.zeros((n, L)) for k in keys}
    ra = {k: np.zeros((n, L)) for k in keys} if A_blocks is not None else None
    rank = {k: np.zeros(n, int) for k in keys}
    for bi in range(n):
        y_ok = np.isfinite(y_blocks[bi])
        ok = mask_blocks[bi] & y_ok
        yb = y_blocks[bi][ok]
        t_full, ys = enc.block_local_yardsticks_21(y_blocks[bi], idx_blocks[bi], dates_blocks[bi], y_ok)
        ZY = np.column_stack([np.ones((len(yb), 1)), t_full[ok][:, None], *[v[ok] for v in ys["Y"]]])
        ZM = np.column_stack([ZY, *[v[ok] for v in ys["M"]]])
        Z = {"Y": ZY, "M": ZM}
        for name, cols in variants.items():
            Z[name] = np.column_stack([ZM, *[ys["W"][c][ok] for c in cols]])
        for k in keys:
            Q = enc.orthonormal_basis(Z[k])
            rank[k][bi] = Q.shape[1]
            ry[k][bi, ok] = enc.resid(Q, yb)
            if ra is not None:
                ra[k][bi, ok] = enc.resid(Q, A_blocks[bi][ok])
    syy = {k: (ry[k] ** 2).sum(1) for k in keys}
    saa = {k: (ra[k] ** 2).sum(1) for k in keys} if ra is not None else None
    return ry, ra, syy, saa, rank


# ---------------------------------------------------------------- shared loading

def load():
    enc.frozen.check_fixed(enc.CANON)
    d = json.loads((enc.CANON / "daily4.json").read_text())
    truth = json.loads((enc.CANON / "truth.json").read_text())
    days = d["days"]
    pre = [b for b in truth["blocks"] if b["period"] == "pre"]
    ipre = np.array([b["start"] for b in pre])[:, None] + np.arange(L)
    assert len(pre) == 60
    primary = json.loads((RES / "encompassing-main-20261114.json").read_text())
    return d, days, pre, ipre, primary


def five_point_rho(A, Y):
    sub = [0, 5, 10, 15, 20]
    ra, rt = A[:, sub], Y[:, sub]
    okc = np.isfinite(ra).all(1) & np.isfinite(rt).all(1)
    if okc.sum() <= 10:
        return None
    oq = np.array([-10, -5, 0, 5, 10.0])
    P = np.eye(5) - np.vstack([np.ones(5), oq]).T @ np.linalg.pinv(np.vstack([np.ones(5), oq]).T)
    ea, et = ra[okc] @ P, rt[okc] @ P
    den = math.sqrt(float((ea * ea).sum() * (et * et).sum()))
    return float((ea * et).sum() / den) if den > 1e-12 else None


def coarse_responses(days, yk):
    """The deterministic coarse responses exactly as constructed in encompassing_rcrt.cmd_calibrate."""
    n = len(days)
    ix = np.arange(n, dtype=float)
    yr = np.array([x[:4] for x in days])
    mo = np.array([x[:7] for x in days])
    wk = np.array(["%d-%02d" % dt.date.fromisoformat(x).isocalendar()[:2] for x in days])
    mend = np.array([i for i in range(n) if i == n - 1 or mo[i + 1] != mo[i]])
    wend = np.array([i for i in range(n) if i == n - 1 or wk[i + 1] != wk[i]])

    def hold(groups, arr):
        z = np.empty(n)
        for g in np.unique(groups):
            m = groups == g
            z[m] = arr[m].mean()
        return z

    yt = np.empty(n)
    for v in np.unique(yr):
        m = yr == v
        yt[m] = np.polyval(np.polyfit(ix[m], yk[m], 1), ix[m]) if m.sum() > 2 else yk[m].mean()
    return {"year_mean": hold(yr, yk), "year_trend": yt, "month_end": np.interp(ix, mend, yk[mend]),
            "month_spline": enc.natural_spline(ix, mend.astype(float), yk[mend]),
            "week_mean_hold": hold(wk, yk), "week_iso": np.interp(ix, wend, yk[wend]),
            "week_spline": enc.natural_spline(ix, wend.astype(float), yk[wend]), "daily": yk}


# ---------------------------------------------------------------- 1 coarse reconstructions

def analysis_coarse(d, days, ipre, primary):
    out = {"cells": {}, "real": {}, "comparison": {}}
    dates = [[days[i] for i in row] for row in ipre]
    dummy = np.ones((1, len(ipre)))
    for k in enc.SERIES:
        yk = np.asarray(d[k], float)
        Y = yk[ipre]
        resp = coarse_responses(days, yk)
        cal = None
        for name in COARSE:
            for rounding in ("none", "2dp"):
                A = resp[name][ipre]
                if rounding == "2dp":
                    A = np.round(A, 2)
                pt, _, _, _ = enc.fit_encompassing_single(Y, ipre, dates, A, dummy)
                err = np.abs(A - Y) * 100
                out["cells"][f"{k}|{name}|{rounding}"] = {
                    "medae_bp": float(np.median(err)), "mae_bp_mean": float(err.mean()),
                    "rho_cd_5point": five_point_rho(A, Y), "points": {t: float(pt[t]) for t in enc.TIERS}}
        for model, rec in primary["models"].items():
            c = rec["series"][k]
            out["real"][f"{model}|{k}"] = {"medae_bp": c.get("mae_bp_median"), "mae_bp_mean": c.get("mae_bp_mean"),
                                           "rho_cd_5point": c.get("rho_cd_5point"),
                                           "points": {t: c["tiers"][t]["point"] for t in enc.TIERS} if c.get("tiers") else None}
        for name in COARSE[:-1]:
            for rounding in ("none", "2dp"):
                cm = out["cells"][f"{k}|{name}|{rounding}"]["medae_bp"]
                worse = [m for m in primary["models"] if (primary["models"][m]["series"][k].get("mae_bp_median") or -1) >= cm]
                out["comparison"][f"{k}|{name}|{rounding}"] = {"coarse_medae_bp": cm, "models_with_medae_at_or_above": worse}
    return out


# ---------------------------------------------------------------- 2 anchor-only slopes

def analysis_anchor(d, days, sims=500, reps=1000):
    """Replays the random stream of critical_review.run exactly, then adds per-replicate point slopes."""
    checked = json.loads((RES / "critical-review-20261115-checked.json").read_text())
    truth = json.loads((enc.CANON / "truth.json").read_text())
    pre = [b for b in truth["blocks"] if b["period"] == "pre"]
    recent = [b for b in truth["blocks"] if b["period"] == "recent"]
    boundary = enc.frozen.CLOSED["claude-opus-4-5-20251101"][5]
    post = [b for b in recent if enc.frozen.boundary_class(b["dates"], boundary) == "post"]
    index = lambda blocks: np.array([b["start"] for b in blocks])[:, None] + np.arange(L)
    ipre, ipost = index(pre), index(post)
    rng = np.random.default_rng(20261115)
    cal_w = enc.boot_weights(rng, 60, reps)
    enc.boot_weights(rng, 10, reps)  # post weights: drawn to keep the stream aligned
    out = {"cells": {}, "reproduced_rates": True}
    for country in enc.SERIES:
        y = np.array(d[country])
        ypost = y[ipost]
        ym, ry, syy, _ = enc.precompute_encompassing(y[ipre], ipre, [[days[i] for i in row] for row in ipre], np.ones(ipre.shape, bool))
        paths = crit.coarse_paths(days, y)
        for name, path in paths.items():
            for noise in (0, 2, 8):
                n = 1 if noise == 0 else sims
                A = path[ipre][None] + rng.normal(0, noise / 100, (n, *ipre.shape))
                lo = crit.lower_batch(ym, ry, syy, A, cal_w)
                passed = np.logical_and.accumulate(lo > 0, axis=1)
                over = passed[:, 2] if name == "monthly_state" else passed[:, 3]
                saved = checked["nulls"][f"{country}|{name}|noise{noise}"]
                assert int(over.sum()) == saved["overclassification"]["count"], (country, name, noise)
                assert int((lo[:, 3] > 0).sum()) == saved["single_W"]["count"], (country, name, noise)
                points = {t: enc.residual_cross(ry[t], A).sum(axis=-1) / syy[t].sum() for t in ("Y", "M", "W")}
                out["cells"][f"{country}|{name}|noise{noise}"] = {
                    t: summary(points[t]) for t in (("M", "W") if name == "monthly_state" else ("W",))}
        center = float(ypost.mean())
        profiles = ["constant", "weekly"] + [f"{p}|{lam}" for lam in (0, .3, 1) for p in ("positive_level", "inverted_level")]
        for _ in profiles:
            for noise in (2, 8):
                rng.normal(0, noise / 100, (sims, *ipost.shape))  # post-control draws: stream alignment only
        del center
    tops = {}
    for name in crit.coarse_paths(days, np.array(d["US10Y"])):
        for t in (("M", "W") if name == "monthly_state" else ("W",)):
            vals = [(v[t]["q975"], key) for key, v in out["cells"].items() if key.split("|")[1] == name]
            tops[f"{name}|{t}"] = {"max_q975": max(vals)[0], "at": max(vals)[1]}
    w_all = [(v["W"]["q975"], key) for key, v in out["cells"].items()]
    out["upper_end"] = {"by_response": tops, "W_over_all_six": {"max_q975": max(w_all)[0], "at": max(w_all)[1]}}
    return out


# ---------------------------------------------------------------- 3 weekly-basis ablation

def lowers_multi(ym, ry, syy, mask_b, W_b, A_batch):
    """Lower 2.5% bounds for level, Y, M and every weekly variant, with eval_batch's exact arithmetic."""
    A0 = np.where(mask_b[None, :, :], A_batch, 0.0)
    cnt = np.maximum(mask_b.sum(1), 1)
    am = A0.sum(2) / cnt[None, :]
    ws = W_b.sum(1)
    my = (W_b @ ym) / ws
    syy0 = (W_b @ (ym ** 2)) / ws - my ** 2
    ma = (am @ W_b.T) / ws[None, :]
    sya0 = ((ym[None, :] * am) @ W_b.T) / ws[None, :] - my[None, :] * ma
    with np.errstate(divide="ignore", invalid="ignore"):
        b0 = np.where(syy0[None, :] > 1e-12, sya0 / syy0[None, :], np.nan)
    lo = {"level": np.nanpercentile(b0, 2.5, axis=1)}
    for t, r in ry.items():
        sya = enc.residual_cross(r, A0)
        num, den = sya @ W_b.T, syy[t] @ W_b.T
        with np.errstate(divide="ignore", invalid="ignore"):
            bb = np.where(den[None, :] > 1e-12, num / den[None, :], np.nan)
        lo[t] = np.nanpercentile(bb, 2.5, axis=1)
    return lo


def variant_design(yk, I_b, dates_b, mask_b):
    ym, ryE, syyE, _ = enc.precompute_encompassing(yk[I_b], I_b, dates_b, mask_b)
    ryV, _, syyV, _, _ = project(yk[I_b], I_b, dates_b, mask_b, variants={k: v for k, v in VARIANTS.items() if k != "W-full"})
    ry = {"Y": ryE["Y"], "M": ryE["M"], "W-full": ryE["W"], **{k: ryV[k] for k in VARIANTS if k != "W-full"}}
    syy = {"Y": syyE["Y"], "M": syyE["M"], "W-full": syyE["W"], **{k: syyV[k] for k in VARIANTS if k != "W-full"}}
    return ym, ry, syy


def analysis_ablation_synthetic(d, days, sims=500, boot_reps=1000, log=print):
    """Replays encompassing_rcrt.cmd_calibrate's random stream draw by draw; only the scoring differs."""
    frozen = enc.frozen
    n_days = len(days)
    ix = np.arange(n_days, dtype=float)
    yr = np.array([x[:4] for x in days])
    mo = np.array([x[:7] for x in days])
    wk = np.array(["%d-%02d" % dt.date.fromisoformat(x).isocalendar()[:2] for x in days])
    mend = np.array([i for i in range(n_days) if i == n_days - 1 or mo[i + 1] != mo[i]])
    wend = np.array([i for i in range(n_days) if i == n_days - 1 or wk[i + 1] != wk[i]])
    y = {k: np.asarray(d[k], float) for k in enc.SERIES}
    resp = {k: {} for k in enc.SERIES}
    rng = np.random.default_rng(20261150)

    def hold(groups, arr, how):
        z = np.empty(n_days)
        for g in np.unique(groups):
            m = groups == g
            z[m] = arr[m][-1] if how == "close" else arr[m].mean()
        return z

    w_groups, st = [], 0
    for i in range(n_days):
        if i == n_days - 1 or wk[i + 1] != wk[i]:
            w_groups.append((st, i + 1))
            st = i + 1
    for k, yk in y.items():
        r = resp[k]
        r["daily"] = yk
        r["year_mean"] = hold(yr, yk, "mean")
        yt = np.empty(n_days)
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
            kn = np.arange(p, n_days, 5)
            r[f"week_phase_{p}"] = np.interp(ix, kn, yk[kn])
        r["week_close_hold"] = hold(wk, yk, "close")
        r["week_mean_hold"] = hold(wk, yk, "mean")
        r["week_spline"] = enc.natural_spline(ix, wend.astype(float), yk[wend])
        r["biweek_end_interp"] = np.interp(ix, wend[::2], yk[wend[::2]])
        mids = np.array([(s + e - 1) / 2.0 for s, e in w_groups])
        means = np.array([yk[s:e].mean() for s, e in w_groups])
        r["week_mean_mid_interp"] = np.interp(ix, mids, means)
        r["every7_interp"] = np.interp(ix, np.arange(0, n_days, 7), yk[np.arange(0, n_days, 7)])
        r["every10_interp"] = np.interp(ix, np.arange(0, n_days, 10), yk[np.arange(0, n_days, 10)])
        r["week_combo_iso_mean"] = 0.5 * r["week_iso"] + 0.5 * r["week_mean_hold"]
        r["week_combo_phase0_2"] = 0.5 * r["week_phase_0"] + 0.5 * r["week_phase_2"]
        r["week_iso_round_5"] = np.round(r["week_iso"] / 0.05) * 0.05
        for base_name in ("week_iso", "month_end"):
            for lam in (0.05, 0.1, 0.2, 0.3, 0.5, 0.75):
                r[f"mix|{base_name}|{lam}"] = (1.0 - lam) * r[base_name] + lam * yk
        chg = np.abs(np.diff(yk, prepend=yk[0]))
        r["month_end_plus_events"] = np.where(chg >= np.quantile(chg, 0.95), yk, r["month_end"])
        r["month_end_plus_random30"] = np.where(rng.random(n_days) < 0.30, yk, r["month_end"])

    def draw_blocks(period):
        a, b, n = period
        elig = [i for i in range(enc.SHIFT + 10, n_days - L - 10) if a <= days[i] and days[i + L - 1] <= b]
        for _ in range(200):
            got = []
            for i in rng.permutation(elig):
                if all(abs(int(i) - j) >= L for j in got):
                    got.append(int(i))
                    if len(got) == n:
                        return sorted(got)
        raise RuntimeError(f"cannot fit {n} blocks")

    null_names = ["const_mean", "pure_noise", "year_mean", "year_trend", "month_mean", "month_close_hold", "month_end",
                  "month_spline", "week_mean_hold", "week_close_hold", "week_iso", "week_phase_0", "week_phase_2",
                  "week_spline", "biweek_end_interp", "week_mean_mid_interp", "every7_interp", "every10_interp",
                  "week_combo_iso_mean", "week_combo_phase0_2", "week_iso_round_5", "week_iso_ar08"]
    null_scenarios = [(s, 0.0) for s in null_names] + [("week_iso", 0.05), ("week_combo_iso_mean", 0.05)]
    alt = ([(f"mix|week_iso|{lam}", 0.0) for lam in (0.05, 0.1, 0.2, 0.3, 0.5, 0.75)]
           + [(f"mix|month_end|{lam}", 0.0) for lam in (0.05, 0.1, 0.2, 0.3, 0.5, 0.75)]
           + [(f"partial|{p}", 0.0) for p in (0.1, 0.3, 0.5)]
           + [("month_end_plus_events", 0.0), ("month_end_plus_random30", 0.0), ("daily", 0.0), ("daily", 0.05)])
    all_sc = null_scenarios + alt
    noises = (2, 8)
    combos0 = [(sc, nz) for sc, ms in all_sc if ms == 0.0 for nz in noises]
    combos5 = [(sc, nz) for sc, ms in all_sc if ms == 0.05 for nz in noises]
    names = list(VARIANTS)
    single = {(v, k, sc, nz, ms): np.zeros(sims, bool) for v in names for k in enc.SERIES for sc, ms in all_sc for nz in noises}
    gate = {key: np.zeros(sims, bool) for key in single}
    t0 = time.monotonic()

    def record(k, combos, ms, lo, s):
        base = (lo["level"] > 0) & (lo["Y"] > 0) & (lo["M"] > 0)
        for ci, (sc, nz) in enumerate(combos):
            for v in names:
                single[(v, k, sc, nz, ms)][s] = lo[v][ci] > 0
                gate[(v, k, sc, nz, ms)][s] = base[ci] & (lo[v][ci] > 0)

    for s in range(sims):
        pre_s = draw_blocks(frozen.PRE)
        draw_blocks(frozen.RECENT)
        Ipre = np.array(pre_s)[:, None] + np.arange(L)[None, :]
        d_pre = [[days[idx] for idx in row] for row in Ipre]
        W_pre = enc.boot_weights(rng, len(Ipre), boot_reps)
        enc.boot_weights(rng, 10, boot_reps)  # W_post
        mask0 = np.ones(Ipre.shape, dtype=bool)
        mask5 = rng.random(Ipre.shape) >= 0.05
        keep5 = mask5.sum(1) >= 18
        Ipre5, mask5_k = Ipre[keep5], mask5[keep5]
        d_pre5 = [d_pre[i] for i in range(len(Ipre)) if keep5[i]]
        W_pre5 = enc.boot_weights(rng, len(Ipre5), boot_reps)
        for k in enc.SERIES:
            yk, resp_k = y[k], resp[k]

            def ar1_noise(sd, ar=0.8):
                e = rng.normal(0, sd * math.sqrt(1 - ar * ar), n_days)
                e[0] /= math.sqrt(1 - ar * ar)
                for i in range(1, n_days):
                    e[i] += ar * e[i - 1]
                return e

            p_masks = {p: rng.random(Ipre.shape) < p for p in (0.1, 0.3, 0.5)}
            A0 = np.empty((len(combos0), len(Ipre), L))
            for ci, (sc, nz) in enumerate(combos0):
                sd = nz / 100.0
                if sc == "const_mean":
                    base = np.full(Ipre.shape, yk[Ipre].mean())
                elif sc == "pure_noise":
                    base = np.zeros(Ipre.shape)
                elif sc.startswith("partial|"):
                    base = np.where(p_masks[float(sc.split("|")[1])], yk[Ipre], resp_k["month_end"][Ipre])
                elif sc == "week_iso_ar08":
                    A0[ci] = resp_k["week_iso"][Ipre] + ar1_noise(sd, 0.8)[Ipre]
                    continue
                else:
                    base = resp_k[sc][Ipre]
                A0[ci] = base + rng.normal(0, sd, Ipre.shape)
            ym, ry, syy = variant_design(yk, Ipre, d_pre, mask0)
            record(k, combos0, 0.0, lowers_multi(ym, ry, syy, mask0, W_pre, A0), s)
            A5 = np.empty((len(combos5), len(Ipre5), L))
            for ci, (sc, nz) in enumerate(combos5):
                A5[ci] = resp_k[sc][Ipre5] + rng.normal(0, nz / 100.0, Ipre5.shape)
            ym, ry, syy = variant_design(yk, Ipre5, d_pre5, mask5_k)
            record(k, combos5, 0.05, lowers_multi(ym, ry, syy, mask5_k, W_pre5, A5), s)
            rng.normal(0, 0.02, (1, 10, L))  # post10 null answers
            for ar in (0.0, 0.8):  # coverage errors
                rng.normal(0, 0.02, n_days) if ar == 0.0 else ar1_noise(0.02, ar)
        if (s + 1) % 25 == 0:
            log(f"ablation sim {s + 1}/{sims} elapsed {time.monotonic() - t0:.1f}s")

    saved = json.loads((RES / "encompassing-calibration-20261114.json").read_text())
    mismatches = []
    out = {"scenarios": {}, "pairs": {}}
    for sc, ms in all_sc:
        key_sc = f"{sc}|miss{ms:g}"
        role = "alternative" if (sc, ms) in alt else "null"
        cells = {}
        for k in enc.SERIES:
            for nz in noises:
                c = {v: {"single_W": rate(single[(v, k, sc, nz, ms)]), "gate_W": rate(gate[(v, k, sc, nz, ms)])} for v in names}
                ref = saved["scenarios"][key_sc]["cells"][f"{k}|noise{nz}"]
                if c["W-full"]["single_W"]["rate"] != ref["single_betaW"]["rate"] or c["W-full"]["gate_W"]["rate"] != ref["enc"]["classes"]["above_weekly"]:
                    mismatches.append(f"{key_sc}|{k}|noise{nz}")
                pairs = {}
                for a, b, label in PAIRS:
                    pairs[label] = {"from": a, "to": b,
                                    "single_W": paired_wald(single[(a, k, sc, nz, ms)], single[(b, k, sc, nz, ms)]),
                                    "gate_W": paired_wald(gate[(a, k, sc, nz, ms)], gate[(b, k, sc, nz, ms)])}
                cells[f"{k}|noise{nz}"] = {"variants": c, "pairs": pairs}
        out["scenarios"][key_sc] = {"role": role, "expected_label": saved["scenarios"][key_sc]["expected"], "cells": cells}
    out["w_full_reproduces_saved_calibration"] = not mismatches
    out["mismatches"] = mismatches
    out["elapsed_s"] = time.monotonic() - t0
    return out


def real_cells(d, days, ipre, primary):
    """Per-cell masked block arrays exactly as score_cell keeps them, in primary model/series order."""
    cells = []
    for model, rec in primary["models"].items():
        answers = enc.frozen.open_answers(enc.CANON, model)[0] if rec["kind"] == "open" else enc.frozen.closed_answers(enc.CANON, model)
        for k in enc.SERIES:
            pre = [b for b in json.loads((enc.CANON / "truth.json").read_text())["blocks"] if b["period"] == "pre"]
            A = np.array([[answers.get(f"{date}|{k}|num", np.nan) for date in b["dates"]] for b in pre], float)
            yk = np.asarray(d[k], float)
            keep = (np.isfinite(A) & np.isfinite(yk[ipre])).sum(1) >= 18
            cells.append((model, k, yk, ipre[keep], A[keep], hashlib.sha256(A.tobytes()).hexdigest()))
    return cells


def main_table_weights(primary):
    """Replays encompassing_rcrt.cmd_score in memory and captures the bootstrap weights each primary cell used.

    score_cell draws its weights first from the shared stream; a copy of the generator state taken on entry yields
    exactly that draw without disturbing the stream. Nothing is written: write_atomic is replaced by a capture.
    The replayed labels and intervals must reproduce the archive to numerical precision.
    """
    captured, weights, order = {}, [], []
    orig_cell, orig_write = enc.score_cell, enc.write_atomic

    def cell(days, y_full, Ipre, Apre, Ipost, Apost, rng, *a, **k):
        keep = (np.isfinite(Apre) & np.isfinite(y_full[Ipre])).sum(1) >= 18
        peek = np.random.default_rng()
        peek.bit_generator.state = rng.bit_generator.state
        weights.append(enc.boot_weights(peek, int(keep.sum()), enc.B_MAIN))
        return orig_cell(days, y_full, Ipre, Apre, Ipost, Apost, rng, *a, **k)

    # Later acquisitions share this store. Reproduce only the model set of
    # the archive whose per-cell bootstrap stream we are reconstructing.
    orig_open, orig_closed = enc.frozen.OPEN, enc.frozen.CLOSED
    enc.score_cell, enc.write_atomic = cell, lambda path, obj: captured.update(obj=obj)
    try:
        enc.frozen.OPEN = {k: v for k, v in orig_open.items() if k in primary["models"]}
        enc.frozen.CLOSED = {k: v for k, v in orig_closed.items() if k in primary["models"]}
        enc.cmd_score()
    finally:
        enc.score_cell, enc.write_atomic = orig_cell, orig_write
        enc.frozen.OPEN, enc.frozen.CLOSED = orig_open, orig_closed
    replay = captured["obj"]["models"]
    for model, rec in replay.items():
        for k in enc.SERIES:
            order.append(f"{model}|{k}")
            a, b = rec["series"][k].get("tiers"), primary["models"][model]["series"][k].get("tiers")
            assert rec["series"][k]["label"] == primary["models"][model]["series"][k]["label"]
            assert (a is None) == (b is None) and (a is None or all(
                np.allclose(a[t]["ci"], b[t]["ci"], rtol=0, atol=1e-10) for t in enc.TIERS
            )), (model, k)
    assert list(replay) == list(primary["models"]) and len(order) == len(weights)
    return dict(zip(order, weights))


def analysis_real(d, days, ipre, primary, reps=enc.B_MAIN):
    """Ablation slopes (analysis 3, real part), rho/kappa (analysis 4) and ranks on the reference."""
    main_w = main_table_weights(primary)
    out = {"ablation": {}, "rhokappa": {}, "answer_matrix_sha256": {}, "bootstrap": {"reps": reps, "seed": enc.SEED + 2,
           "stream": "the primary table's own per-cell weights, captured by replaying cmd_score (intervals verified equal)"}}
    for model, k, yk, Ik, Ak, h in real_cells(d, days, ipre, primary):
        key = f"{model}|{k}"
        out["answer_matrix_sha256"][key] = h
        if len(Ik) < 30:
            out["ablation"][key] = out["rhokappa"][key] = {"undecidable": True, "n_valid_blocks": int(len(Ik))}
            continue
        dates_k = [[days[i] for i in row] for row in Ik]
        ok = np.isfinite(Ak) & np.isfinite(yk[Ik])
        ry, ra, syy, saa, _ = project(yk[Ik], Ik, dates_k, ok, np.where(ok, Ak, 0.0))
        _, ryE, syyE, _ = enc.precompute_encompassing(yk[Ik], Ik, dates_k, ok)
        for t, e in (("Y", "Y"), ("M", "M"), ("W-full", "W")):
            assert np.allclose(ry[t], ryE[e], atol=1e-10), (key, t)
        A0 = np.where(ok, Ak, 0.0)
        Wb = main_w[key]
        assert Wb.shape == (reps, len(Ik))
        cross = {t: enc.residual_cross(ry[t], A0) for t in ry}
        saved = primary["models"][model]["series"][k]["tiers"]
        abl = {"n_valid_blocks": int(len(Ik))}
        for v in VARIANTS:
            pt = float(cross[v].sum() / syy[v].sum())
            bt = (Wb @ cross[v]) / (Wb @ syy[v])
            abl[v] = {"point": pt, "ci": [enc.pct(bt, 2.5), enc.pct(bt, 97.5)]}
        assert abs(abl["W-full"]["point"] - saved["W"]["point"]) < 1e-9, key
        assert np.allclose(abl["W-full"]["ci"], saved["W"]["ci"], rtol=0, atol=1e-10), key
        abl["W-full_saved_ci"] = saved["W"]["ci"]
        abl["point_range_over_variants"] = [min(abl[v]["point"] for v in VARIANTS), max(abl[v]["point"] for v in VARIANTS)]
        out["ablation"][key] = abl
        rk = {"n_valid_blocks": int(len(Ik))}
        for t, name in (("Y", "Y"), ("M", "M"), ("W-full", "W")):
            # sum(ry*a) == sum(ry*ra) because the residual maker is symmetric and idempotent
            assert np.isclose(cross[t].sum(), np.einsum("nl,nl->", ry[t], ra[t]), rtol=1e-9, atol=1e-10)
            rho = cross[t].sum() / math.sqrt(saa[t].sum() * syy[t].sum())
            kappa = math.sqrt(saa[t].sum() / syy[t].sum())
            slope = cross[t].sum() / syy[t].sum()
            assert np.isclose(slope, rho * kappa, rtol=1e-10, atol=1e-12) and abs(slope - saved[name]["point"]) < 1e-9
            num, sa, sy = Wb @ cross[t], Wb @ saa[t], Wb @ syy[t]
            rb, kb = num / np.sqrt(sa * sy), np.sqrt(sa / sy)
            rk[name] = {"rho": rho, "rho_ci": [enc.pct(rb, 2.5), enc.pct(rb, 97.5)], "kappa": kappa,
                        "kappa_ci": [enc.pct(kb, 2.5), enc.pct(kb, 97.5)], "slope": slope}
        out["rhokappa"][key] = rk
    return out


def reference_ranks(d, days, ipre):
    out = {}
    dates = [[days[i] for i in row] for row in ipre]
    for k in enc.SERIES:
        yk = np.asarray(d[k], float)
        ry, _, syy, _, rank = project(yk[ipre], ipre, dates, np.ones(ipre.shape, bool))
        out[k] = {v: {"rank_min_max": [int(rank[v].min()), int(rank[v].max())],
                      "df_min_max": [int(L - rank[v].max()), int(L - rank[v].min())],
                      "residual_sd_bp": float(math.sqrt(syy[v].sum() / (L * len(ipre) - rank[v].sum())) * 100)}
                  for v in ("M", *VARIANTS)}
    return out


# ---------------------------------------------------------------- read-only summaries of saved results

def saved_summaries(primary):
    checked = json.loads((RES / "critical-review-20261115-checked.json").read_text())
    gate_changes, gate0_decisive, mae, controls = [], [], {}, {}
    for model, rec in primary["models"].items():
        for k, c in rec["series"].items():
            if not c.get("tiers"):
                continue
            lo = {t: c["tiers"][t]["ci"][0] for t in enc.TIERS}
            single_w = lo["W"] > 0
            if single_w != (c["label"] == "above_weekly"):
                gate_changes.append(f"{model}|{k}")
            no_gate0 = ("none" if not lo["Y"] > 0 else "above_year" if not lo["M"] > 0 else "above_monthly" if not lo["W"] > 0 else "above_weekly")
            if no_gate0 != c["label"]:
                gate0_decisive.append(f"{model}|{k}")
            mae[f"{model}|{k}"] = {"medae_bp": c["mae_bp_median"], "mae_bp_mean": c["mae_bp_mean"]}
            if c["label"] != "none":
                controls[f"{model}|{k}"] = {"label": c["label"], "shift250": c["control_fake_date"],
                                            "post_boundary": c["control_post_boundary"], "flags": c["flags"]}
    post_null = {k: {t: v[t]["target_only"]["rate"] for t in ("Y", "M", "W")}
                 for k, v in checked["post_controls"].items() if "|constant|" in k}
    rates = [r for v in post_null.values() for r in v.values()]
    return {"cells_where_YM_gates_change_single_W": gate_changes, "cells_where_gate0_decides_label": gate0_decisive,
            "errors": mae, "detected_cell_controls": controls,
            "post_boundary_constant_null_target_only": post_null, "post_null_rate_range": [min(rates), max(rates)]}


def run(parts, sims, reps, log=print):
    t0 = time.monotonic()
    d, days, pre, ipre, primary = load()
    out = {"spec_sha256": enc.sha(HERE / "revision-plan-20261116.md"), "code_sha256": enc.sha(Path(__file__)),
           "scoring_sha256": enc.sha(HERE / "encompassing_rcrt.py"), "critical_review_sha256": enc.sha(HERE / "critical_review.py"),
           "daily4_sha256": enc.sha(enc.CANON / "daily4.json"), "truth_sha256": enc.sha(enc.CANON / "truth.json"),
           "primary_result_sha256": enc.sha(RES / "encompassing-main-20261114.json"),
           "calibration_result_sha256": enc.sha(RES / "encompassing-calibration-20261114.json"),
           "critical_review_result_sha256": enc.sha(RES / "critical-review-20261115-checked.json"),
           "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
           "dirty": bool(subprocess.check_output(["git", "status", "--porcelain", "--", str(HERE)], text=True).strip()),
           "config": {"parts": parts, "sims": sims, "calibration_bootstrap": reps, "real_bootstrap": enc.B_MAIN,
                      "seeds": {"coarse": 20261116, "rhokappa": "real bootstrap seed", "anchor": 20261115,
                                "ablation_synthetic": 20261150, "real_bootstrap": enc.SEED + 2},
                      "variants": {k: list(v) for k, v in VARIANTS.items()},
                      "weekly_columns": ["wk_mean", "wk_close", "wk_iso", "wk_spline", "wk_phase_0", "wk_phase_1",
                                         "wk_phase_2", "wk_phase_3", "wk_phase_4"]},
           "timing_s": {}}
    out["saved_summaries"] = saved_summaries(primary)
    if "coarse" in parts:
        s = time.monotonic(); out["coarse"] = analysis_coarse(d, days, ipre, primary); out["timing_s"]["coarse"] = time.monotonic() - s
        log(f"coarse done {time.monotonic() - t0:.1f}s")
    if "anchor" in parts:
        s = time.monotonic(); out["anchor"] = analysis_anchor(d, days, sims, reps); out["timing_s"]["anchor"] = time.monotonic() - s
        log(f"anchor done {time.monotonic() - t0:.1f}s")
    if "real" in parts:
        s = time.monotonic()
        out["reference_ranks"] = reference_ranks(d, days, ipre)
        out["real"] = analysis_real(d, days, ipre, primary)
        out["timing_s"]["real"] = time.monotonic() - s
        log(f"real done {time.monotonic() - t0:.1f}s")
    if "ablation" in parts:
        s = time.monotonic(); out["ablation_synthetic"] = analysis_ablation_synthetic(d, days, sims, reps, log)
        out["timing_s"]["ablation"] = time.monotonic() - s
        log(f"ablation done {time.monotonic() - t0:.1f}s")
    out["elapsed_s"] = time.monotonic() - t0
    return jsonable(out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--parts", default="coarse,anchor,real,ablation")
    p.add_argument("--sims", type=int, default=500)
    p.add_argument("--bootstrap", type=int, default=1000)
    a = p.parse_args()
    if a.output.exists():
        p.error("Output exists; preserve earlier runs")
    started = time.monotonic()
    res = run(a.parts.split(","), a.sims, a.bootstrap, lambda m: print(m, flush=True))
    if time.monotonic() - started > 7200:
        raise TimeoutError("Two-hour comparison budget exceeded")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(res, indent=1, allow_nan=False) + "\n")
    print(f"Saved {a.output}; elapsed={res['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
