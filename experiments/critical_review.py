"""Offline, post-hoc stress checks; never sends queries or changes frozen primary scores."""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("encompassing_review", HERE / "encompassing_rcrt.py")
enc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(enc)


def coarse_paths(days, y):
    """Every reconstruction, including state and derivatives, sees anchors only."""
    n = len(y)
    x = np.arange(n, dtype=float)
    week = [dt.date.fromisoformat(d).isocalendar()[:2] for d in days]
    month = [d[:7] for d in days]

    def anchors(labels):
        return np.array([i for i in range(n) if i == n - 1 or labels[i + 1] != labels[i]])

    def curves(kn):
        v = y[kn]
        j = np.clip(np.searchsorted(kn, x, side="right") - 1, 0, len(kn) - 2)
        h = np.diff(kn).astype(float)
        z = np.clip((x - kn[j]) / h[j], 0, 1)
        linear = np.interp(x, kn, v)
        quadratic = v[j] + z ** 2 * (v[j + 1] - v[j])
        threshold = np.quantile(np.abs(np.diff(v)), .75)
        state = np.where(np.abs(v[j + 1] - v[j]) > threshold, v[j], linear)
        delta = np.diff(v) / h
        slopes = np.zeros(len(kn))
        slopes[0], slopes[-1] = delta[0], delta[-1]
        same = delta[:-1] * delta[1:] > 0
        w1, w2 = 2 * h[1:] + h[:-1], h[1:] + 2 * h[:-1]
        mid = np.zeros(len(kn) - 2)
        mid[same] = (w1[same] + w2[same]) / (w1[same] / delta[:-1][same] + w2[same] / delta[1:][same])
        slopes[1:-1] = mid
        hermite = ((2*z**3-3*z**2+1)*v[j] + (z**3-2*z**2+z)*h[j]*slopes[j]
                   + (-2*z**3+3*z**2)*v[j+1] + (z**3-z**2)*h[j]*slopes[j+1])
        for a in (quadratic, state, hermite):
            a[x < kn[0]], a[x > kn[-1]] = v[0], v[-1]
        return linear, quadratic, state, hermite

    w = curves(anchors(week))
    m = curves(anchors(month))
    return {"weekly_linear": w[0], "weekly_quadratic": w[1], "weekly_state": w[2],
            "weekly_lag5": np.interp(x - 5, x, w[0]), "weekly_hermite": w[3], "monthly_state": m[2]}


def weights(rng, n, reps, length=1, years=None):
    if years is not None:
        groups, inv = np.unique(years, return_inverse=True)
        return enc.boot_weights(rng, len(groups), reps)[:, inv]
    if length == 1:
        return enc.boot_weights(rng, n, reps)
    starts = rng.integers(0, n, size=(reps, (n + length - 1) // length))
    indices = ((starts[:, :, None] + np.arange(length)) % n).reshape(reps, -1)[:, :n]
    out = np.zeros((reps, n))
    np.add.at(out, (np.arange(reps)[:, None], indices), 1)
    return out


def sufficient(y, indices, days, answers):
    mask = np.isfinite(answers) & np.isfinite(y[indices])
    keep = mask.sum(1) >= 18
    ii, aa, mask = indices[keep], answers[keep], mask[keep]
    ym, ry, syy, _ = enc.precompute_encompassing(y[ii], ii, [[days[i] for i in row] for row in ii], mask)
    a0 = np.where(mask, aa, 0.)
    return keep, ym, a0.sum(1) / mask.sum(1), ry, syy, a0


def fit_stats(stats, W):
    keep, ym, am, ry, syy, a0 = stats
    w = W[:, keep]
    total = w.sum(1)
    vy = (w @ ym**2) / total - ((w @ ym) / total)**2
    cov = (w @ (ym * am)) / total - (w @ ym) * (w @ am) / total**2
    pt = [float(np.mean(ym*am) - ym.mean()*am.mean()) / float(np.var(ym))]
    bt = [cov / vy]
    for t in ("Y", "M", "W"):
        cross = enc.residual_cross(ry[t], a0)
        pt.append(float(cross.sum() / syy[t].sum()))
        bt.append((w @ cross) / (w @ syy[t]))
    return np.array(pt), np.array(bt).T


def simultaneous(point, draws):
    sd = draws.std(0, ddof=1)
    active = sd > 1e-12
    q = float(np.quantile(np.max(np.abs((draws[:, active] - point[active]) / sd[active]), axis=1), .95))
    return q, point - q * sd, point + q * sd


def lower_batch(ym, ry, syy, answers, W):
    """Fixed design/mask, independent synthetic answer arrays; bounded batch memory."""
    lowers = []
    for start in range(0, len(answers), 25):
        aa = answers[start:start+25]
        am = aa.mean(2)
        my = W @ ym / W.sum(1)
        var = W @ ym**2 / W.sum(1) - my**2
        level = ((am * ym) @ W.T / W.sum(1) - (am @ W.T / W.sum(1)) * my) / var
        cols = [np.quantile(level, .025, axis=1)]
        for t in ("Y", "M", "W"):
            cross = enc.residual_cross(ry[t], aa)
            cols.append(np.quantile((cross @ W.T) / (W @ syy[t]), .025, axis=1))
        lowers.append(np.array(cols).T)
    return np.concatenate(lowers)


def rate(bits):
    n = len(bits)
    return {"count": int(np.sum(bits)), "n": n, "rate": float(np.mean(bits)),
            "wilson95": enc.wilson(int(np.sum(bits)), n) if n > 1 else None}


def run(sims=500, reps=1000, empirical_reps=5000):
    started = time.monotonic()
    enc.frozen.check_fixed(enc.CANON)
    d = json.loads((enc.CANON / "daily4.json").read_text())
    truth = json.loads((enc.CANON / "truth.json").read_text())
    days = d["days"]
    pre = [b for b in truth["blocks"] if b["period"] == "pre"]
    recent = [b for b in truth["blocks"] if b["period"] == "recent"]
    boundary = enc.frozen.CLOSED["claude-opus-4-5-20251101"][5]
    post = [b for b in recent if enc.frozen.boundary_class(b["dates"], boundary) == "post"]
    index = lambda blocks: np.array([b["start"] for b in blocks])[:, None] + np.arange(enc.L)
    ipre, ipost = index(pre), index(post)
    assert len(ipre) == 60 and len(ipost) == 10
    assert np.all(np.diff(ipre[:, 0]) > 0), "Moving blocks require chronological primary blocks"
    for model in ("claude-opus-4-5-20251101", "gpt-5.4-mini-2026-03-17"):
        same_post = [b for b in recent if enc.frozen.boundary_class(b["dates"], enc.frozen.CLOSED[model][5]) == "post"]
        assert [b["start"] for b in same_post] == [b["start"] for b in post]
    rng = np.random.default_rng(20261115)
    config = {"seed": 20261115, "sims": sims, "calibration_bootstrap": reps, "empirical_bootstrap": empirical_reps,
              "null_noise_bp": [0, 2, 8], "post_lambda": [0, .3, 1], "post_noise_bp": [2, 8],
              "families": {"profiles": 112, "closed_us_weekly_contrasts": 6}, "primary_rules_unchanged": True}
    out = {"config": config, "code_sha256": enc.sha(Path(__file__)), "scoring_sha256": enc.sha(HERE / "encompassing_rcrt.py"),
           "spec_sha256": enc.sha(HERE / "critical-review-plan-20261115.md"),
           "daily4_sha256": enc.sha(enc.CANON / "daily4.json"), "truth_sha256": enc.sha(enc.CANON / "truth.json"),
           "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
           "chronological_blocks_verified": True, "closed_post_blocks_identical": True,
           "nulls": {}, "post_controls": {}, "inference": {}}
    cal_w = enc.boot_weights(rng, 60, reps)
    post_w = enc.boot_weights(rng, 10, reps)
    for country in enc.SERIES:
        y = np.array(d[country])
        ypre, ypost = y[ipre], y[ipost]
        args = lambda ii: (y[ii], ii, [[days[i] for i in row] for row in ii], np.ones(ii.shape, bool))
        ym, ry, syy, _ = enc.precompute_encompassing(*args(ipre))
        paths = coarse_paths(days, y)
        for name, path in paths.items():
            for noise in (0, 2, 8):
                n = 1 if noise == 0 else sims
                A = path[ipre][None] + rng.normal(0, noise / 100, (n, *ipre.shape))
                lo = lower_batch(ym, ry, syy, A, cal_w)
                passed = np.logical_and.accumulate(lo > 0, axis=1)
                over = passed[:, 2] if name == "monthly_state" else passed[:, 3]
                out["nulls"][f"{country}|{name}|noise{noise}"] = {"overclassification": rate(over), "single_W": rate(lo[:, 3] > 0)}
        ym, ry, syy, _ = enc.precompute_encompassing(*args(ipost))
        center = float(ypost.mean())
        profiles = {"constant": np.full_like(ypost, center), "weekly": paths["weekly_linear"][ipost]}
        for lam in (0, .3, 1):
            profiles[f"positive_level|{lam}"] = center + lam * (ypost - center)
            profiles[f"inverted_level|{lam}"] = 2*center - ypost.mean(1)[:, None] + lam*(ypost - ypost.mean(1)[:, None])
        for name, base in profiles.items():
            for noise in (2, 8):
                A = base[None] + rng.normal(0, noise/100, (sims, *ipost.shape))
                lo = lower_batch(ym, ry, syy, A, post_w)
                out["post_controls"][f"{country}|{name}|noise{noise}"] = {
                    tier: {"target_only": rate(lo[:, ti] > 0), "level_and_target": rate((lo[:, 0] > 0) & (lo[:, ti] > 0))}
                    for ti, tier in enumerate(("level", "Y", "M", "W")) if ti}
        print(f"calibration complete: {country}, elapsed={time.monotonic()-started:.1f}s", flush=True)

    primary = json.loads((HERE.parent / "results/encompassing-main-20261114.json").read_text())
    stats, keys, answer_hashes = [], [], {}
    for model, record in primary["models"].items():
        answers = enc.frozen.open_answers(enc.CANON, model)[0] if record["kind"] == "open" else enc.frozen.closed_answers(enc.CANON, model)
        for country in enc.SERIES:
            A = np.array([[answers.get(f"{date}|{country}|num", np.nan) for date in b["dates"]] for b in pre])
            stats.append(sufficient(np.array(d[country]), ipre, days, A))
            keys.append(f"{model}|{country}")
            answer_hashes[keys[-1]] = hashlib.sha256(A.tobytes()).hexdigest()
    out["answer_matrix_sha256"] = answer_hashes
    for scheme, length in (("iid", 1), ("moving3", 3), ("moving6", 6), ("year", 1)):
        W = weights(rng, 60, empirical_reps, length, [b["dates"][0][:4] for b in pre] if scheme == "year" else None)
        fits = [fit_stats(s, W) for s in stats]
        points = np.concatenate([p for p, _ in fits])
        draws = np.concatenate([b for _, b in fits], axis=1)
        q, lower, upper = simultaneous(points, draws)
        cells = {}
        for ci, key in enumerate(keys):
            model, country = key.split("|")
            p, b = fits[ci]
            saved = primary["models"][model]["series"][country]["tiers"]
            assert np.allclose(p, [saved[t]["point"] for t in enc.TIERS], atol=1e-8, rtol=0)
            lb, _ = enc.gate_from_boot({t: b[:, j] for j, t in enumerate(enc.TIERS)})
            cells[key] = {"marginal_label": lb, "simultaneous_W": bool(np.all(lower[ci*4:ci*4+4] > 0)),
                          "tiers": {t: {"point": float(p[j]), "marginal_ci": np.quantile(b[:, j], [.025, .975]).tolist(),
                                        "simultaneous_ci": [float(lower[ci*4+j]), float(upper[ci*4+j])]} for j, t in enumerate(enc.TIERS)}}
        cp, cb, ck = [], [], []
        for model, record in primary["models"].items():
            if record["kind"] != "closed":
                continue
            us = keys.index(f"{model}|US10Y")
            for country in ("JP10Y", "DE10Y", "FR10Y"):
                other = keys.index(f"{model}|{country}")
                cp.append(fits[us][0][3] - fits[other][0][3])
                cb.append(fits[us][1][:, 3] - fits[other][1][:, 3])
                ck.append(f"{model}|US-{country}")
        cq, cl, cu = simultaneous(np.array(cp), np.array(cb).T)
        out["inference"][scheme] = {"profile_max_statistic_95": q, "cells": cells, "contrast_max_statistic_95": cq,
                                     "contrasts": {key: {"point": float(cp[j]), "simultaneous_ci": [float(cl[j]), float(cu[j])]} for j, key in enumerate(ck)}}
        print(f"inference complete: {scheme}, elapsed={time.monotonic()-started:.1f}s", flush=True)
    out["elapsed_s"] = time.monotonic() - started
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sims", type=int, default=500)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--empirical-bootstrap", type=int, default=5000)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output exists; preserve earlier runs")
    started = time.monotonic()
    result = run(args.sims, args.bootstrap, args.empirical_bootstrap)
    if time.monotonic() - started > 7200:
        raise TimeoutError("Two-hour comparison budget exceeded")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=1, allow_nan=False) + "\n")
    print(f"Saved {args.output}; elapsed={result['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
