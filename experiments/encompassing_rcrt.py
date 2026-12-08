"""Encompassing RCRT: block-local nested FWL projections and coarse-to-fine sequential gating.

Zero-based overhaul scoring pipeline. Strictly read-only on external answer stores
and Market Data Pipeline inputs; never writes raw answer texts to the repository.

Subcommands:
  score       Re-score the 7 acquired primary models + 100-seed & B=20000 stability + country diffs
  calibrate   Synthetic calibration (null/outside-family, baselines, power floors, coverage, post10)
  robustness  German WT1010 on-the-run check, JA prompts, Opus repeats, rounding ablation, period split
"""
from __future__ import annotations

import csv
import datetime as dt
import hashlib
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RES_DIR = HERE.parent / "results"
BASE_STORE = Path.home() / ".local/share/academic-research"
CANON = BASE_STORE / "jgb-rate-memory-resolution-20261110"

# Reuse immutable hash checks and answer parsers from resolution.py without modifying it
_spec = importlib.util.spec_from_file_location("frozen_resolution", HERE / "resolution.py")
frozen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(frozen)

L = frozen.L  # 21
SHIFT = frozen.SHIFT  # 250
B_MAIN = frozen.B  # 2000
SEED = frozen.SEED  # 20261202
SERIES = ("JP10Y", "US10Y", "DE10Y", "FR10Y")
TIERS = ("level", "Y", "M", "W")
TIER_LABEL = {0: "none", 1: "above_year", 2: "above_monthly", 3: "above_weekly"}
WT1010_URL = "https://api.statistiken.bundesbank.de/rest/data/BBSSY/D.REN.EUR.A630.000000WT1010.A?startPeriod=2010-01-01&endPeriod=2026-11-01"


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write_atomic(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False, allow_nan=False) + "\n")
    os.replace(tmp, path)


def clean_float(x):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return None
    return float(x)


def pct(v: np.ndarray, q: float = 2.5) -> float:
    v = v[np.isfinite(v)]
    return float(np.percentile(v, q)) if len(v) else float("nan")


def wilson(k: int, n: int) -> list[float]:
    if n == 0:
        return [0.0, 1.0]
    z = 1.959963984540054
    p = k / n
    den = 1.0 + z * z / n
    mid = (p + z * z / (2.0 * n)) / den
    rad = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / den
    return [max(0.0, mid - rad), min(1.0, mid + rad)]


def natural_spline(x: np.ndarray, xk: np.ndarray, yk: np.ndarray) -> np.ndarray:
    n = len(xk)
    if n <= 1:
        return np.full_like(x, yk[0], dtype=float)
    if n == 2:
        return np.interp(x, xk, yk)
    h = np.diff(xk)
    A = np.zeros((n, n))
    rhs = np.zeros(n)
    A[0, 0] = A[-1, -1] = 1.0
    for i in range(1, n - 1):
        A[i, i - 1], A[i, i], A[i, i + 1] = h[i - 1], 2.0 * (h[i - 1] + h[i]), h[i]
        rhs[i] = 3.0 * ((yk[i + 1] - yk[i]) / h[i] - (yk[i] - yk[i - 1]) / h[i - 1])
    c = np.linalg.solve(A, rhs)
    b = (yk[1:] - yk[:-1]) / h - h * (2.0 * c[:-1] + c[1:]) / 3.0
    d = (c[1:] - c[:-1]) / (3.0 * h)
    j = np.clip(np.searchsorted(xk, x, side="right") - 1, 0, n - 2)
    t = x - xk[j]
    return yk[j] + b[j] * t + c[j] * t * t + d[j] * t ** 3


def orthonormal_basis(Z: np.ndarray, tol: float = np.finfo(float).eps) -> np.ndarray:
    if Z.shape[1] == 0:
        return np.zeros((Z.shape[0], 0))
    u, s, _ = np.linalg.svd(Z, full_matrices=False)
    keep = s > tol * max(Z.shape) * (s[0] if len(s) else 1.0)
    return u[:, keep]


def resid(Q: np.ndarray, v: np.ndarray) -> np.ndarray:
    # Reorthogonalize: the first subtraction can lose precision when v is
    # almost in the coarse space, as happens for persistent yield levels.
    r = v - Q @ (Q.T @ v)
    return r - Q @ (Q.T @ r)


def residual_cross(residual: np.ndarray, answers: np.ndarray) -> np.ndarray:
    """Blockwise FWL numerators, including batches of synthetic responders.

    Treat inner products within the length-L floating-point dot-product
    error scale as zero. Both the bound and the product scale with each
    operand, so this is independent of the units of yields and answers.
    """
    cross = np.einsum("nl,...nl->...n", residual, answers)
    length = residual.shape[-1]
    eps = np.finfo(cross.dtype).eps
    gamma = length * eps / (1 - length * eps)
    bound = gamma * np.linalg.norm(residual, axis=-1) * np.linalg.norm(answers, axis=-1)
    return np.where(np.abs(cross) <= bound, 0.0, cross)


def boot_weights(rng: np.random.Generator, n: int, reps: int) -> np.ndarray:
    W = np.zeros((reps, n))
    np.add.at(W, (np.arange(reps)[:, None], rng.integers(0, n, size=(reps, n))), 1)
    return W


def block_local_yardsticks_21(y_b: np.ndarray, idx_b: np.ndarray, dates_b: list[str], y_obs_mask_b: np.ndarray | None = None):
    """Construct all nested block-local yardsticks on the 21-day block.

    If the reference itself has a rare missing day (e.g. WT1010 Whit Monday), build the knots
    from observed reference days in the block so the yardstick remains strictly block-local.
    """
    m = L
    t_full = np.linspace(-1.0, 1.0, L)
    if y_obs_mask_b is None:
        y_obs_mask_b = np.isfinite(y_b)

    if not y_obs_mask_b.all():
        obs_i = np.where(y_obs_mask_b)[0]
        if len(obs_i) == 0:
            raise ValueError("Block has zero reference observations")
        y_ref = np.interp(np.arange(m, dtype=float), obs_i.astype(float), y_b[obs_i])
    else:
        y_ref = y_b

    yrs = [d[:4] for d in dates_b]
    mos = [d[:7] for d in dates_b]
    wks = ["%d-%02d" % dt.date.fromisoformat(d).isocalendar()[:2] for d in dates_b]

    def hold_vec(labels, how):
        out = np.empty(m)
        arr_l = np.array(labels)
        for u in dict.fromkeys(labels):
            mask = arr_l == u
            out[mask] = y_ref[mask][-1] if how == "close" else y_ref[mask].mean()
        return out

    def lin_interp(knots):
        knots = sorted(set(knots))
        return np.full(m, y_ref.mean()) if len(knots) <= 1 else np.interp(np.arange(m, dtype=float), np.array(knots, float), y_ref[knots])

    yr_mean = hold_vec(yrs, "mean")
    yr_trend = np.empty(m)
    arr_y = np.array(yrs)
    for u in dict.fromkeys(yrs):
        mask = arr_y == u
        yr_trend[mask] = np.polyval(np.polyfit(t_full[mask], y_ref[mask], 1), t_full[mask]) if mask.sum() >= 2 else y_ref[mask].mean()

    mo_mean = hold_vec(mos, "mean")
    mo_close = hold_vec(mos, "close")
    mo_ends = [max(i for i, x in enumerate(mos) if x == u) for u in dict.fromkeys(mos)]
    mo_knots = sorted(set([0] + mo_ends + [m - 1]))
    mo_interp = lin_interp(mo_knots)
    mo_spline = natural_spline(np.arange(m, dtype=float), np.array(mo_knots, float), y_ref[mo_knots])

    wk_mean = hold_vec(wks, "mean")
    wk_close = hold_vec(wks, "close")
    wk_ends = [max(i for i, x in enumerate(wks) if x == u) for u in dict.fromkeys(wks)]
    wk_knots = sorted(set([0] + wk_ends + [m - 1]))
    wk_iso = lin_interp(wk_knots)
    wk_spline = natural_spline(np.arange(m, dtype=float), np.array(wk_knots, float), y_ref[wk_knots])

    phases = {}
    for p in range(5):
        kn = [i for i, orig in enumerate(idx_b) if int(orig) % 5 == p]
        kn = sorted(set([0] + kn + [m - 1]))
        phases[f"wk_phase_{p}"] = lin_interp(kn)

    return t_full, {
        "Y": (yr_mean, yr_trend),
        "M": (mo_mean, mo_close, mo_interp, mo_spline),
        "W": (wk_mean, wk_close, wk_iso, wk_spline, *[phases[f"wk_phase_{p}"] for p in range(5)]),
    }


def precompute_encompassing(y_blocks: np.ndarray, idx_blocks: np.ndarray, dates_blocks: list[list[str]], mask_blocks: np.ndarray):
    """Precompute nested FWL orthogonal residuals of y and block means for all kept blocks."""
    n = len(y_blocks)
    ry = {t: np.zeros((n, L)) for t in ("Y", "M", "W")}
    syy = {t: np.zeros(n) for t in ("Y", "M", "W")}
    df_rem = {t: np.zeros(n, dtype=int) for t in ("Y", "M", "W")}
    ym = np.empty(n)

    for bi in range(n):
        y_ok = np.isfinite(y_blocks[bi])
        ok = mask_blocks[bi] & y_ok
        yb_full = y_blocks[bi]
        yb = yb_full[ok]
        ym[bi] = yb.mean()

        t_full, ys = block_local_yardsticks_21(yb_full, idx_blocks[bi], dates_blocks[bi], y_ok)
        ones = np.ones((len(yb), 1))
        tcol = t_full[ok][:, None]

        ZY = np.column_stack([ones, tcol, *[v[ok] for v in ys["Y"]]])
        QY = orthonormal_basis(ZY)
        vY = resid(QY, yb)
        ry["Y"][bi, ok] = vY
        syy["Y"][bi] = float(vY @ vY)
        df_rem["Y"][bi] = len(yb) - QY.shape[1]

        ZM = np.column_stack([ZY, *[v[ok] for v in ys["M"]]])
        QM = orthonormal_basis(ZM)
        vM = resid(QM, yb)
        ry["M"][bi, ok] = vM
        syy["M"][bi] = float(vM @ vM)
        df_rem["M"][bi] = len(yb) - QM.shape[1]

        ZW = np.column_stack([ZM, *[v[ok] for v in ys["W"]]])
        QW = orthonormal_basis(ZW)
        vW = resid(QW, yb)
        ry["W"][bi, ok] = vW
        syy["W"][bi] = float(vW @ vW)
        df_rem["W"][bi] = len(yb) - QW.shape[1]

    return ym, ry, syy, df_rem


def precompute_weekly_yardsticks(y_blocks: np.ndarray, idx_blocks: np.ndarray, dates_blocks: list[list[str]], mask_blocks: np.ndarray) -> np.ndarray:
    """Return the 9 block-local weekly/phase yardstick vectors (9, n, L) used in V_W."""
    n = len(y_blocks)
    out = np.zeros((9, n, L))
    for bi in range(n):
        y_ok = np.isfinite(y_blocks[bi])
        _, ys = block_local_yardsticks_21(y_blocks[bi], idx_blocks[bi], dates_blocks[bi], y_ok)
        for ui, vec in enumerate(ys["W"]):
            out[ui, bi] = np.where(mask_blocks[bi], vec, 0.0)
    return out


def fit_encompassing_single(y_blocks: np.ndarray, idx_blocks: np.ndarray, dates_blocks: list[list[str]], A_blocks: np.ndarray, W: np.ndarray):
    """Fit encompassing FWL betas and bootstrap draws for one (n, L) answer matrix A_blocks (nan = missing)."""
    ok_mat = np.isfinite(A_blocks) & np.isfinite(y_blocks)
    ym, ry, syy, df_rem = precompute_encompassing(y_blocks, idx_blocks, dates_blocks, ok_mat)

    cnt = np.maximum(ok_mat.sum(1), 1)
    A0 = np.where(ok_mat, A_blocks, 0.0)
    am = A0.sum(1) / cnt

    point = {}
    boot = {}

    my_pt = float(ym.mean())
    ma_pt = float(am.mean())
    syy0_pt = float(np.mean(ym ** 2) - my_pt ** 2)
    sya0_pt = float(np.mean(ym * am) - my_pt * ma_pt)
    point["level"] = sya0_pt / syy0_pt if syy0_pt > 1e-12 else float("nan")

    w_sum = W.sum(1)
    my = (W @ ym) / w_sum
    ma = (W @ am) / w_sum
    syy0 = (W @ (ym ** 2)) / w_sum - my ** 2
    sya0 = (W @ (ym * am)) / w_sum - my * ma
    with np.errstate(divide="ignore", invalid="ignore"):
        boot["level"] = np.where(syy0 > 1e-12, sya0 / syy0, np.nan)

    for tier in ("Y", "M", "W"):
        sya = residual_cross(ry[tier], A0)
        den_pt = float(syy[tier].sum())
        point[tier] = float(sya.sum() / den_pt) if den_pt > 1e-12 else float("nan")
        num = W @ sya
        den = W @ syy[tier]
        with np.errstate(divide="ignore", invalid="ignore"):
            boot[tier] = np.where(den > 1e-12, num / den, np.nan)

    return point, boot, df_rem, syy


def gate_from_boot(boot: dict[str, np.ndarray]) -> tuple[str, dict]:
    ci = {t: [pct(boot[t], 2.5), pct(boot[t], 97.5)] for t in TIERS}
    if not (ci["level"][0] > 0) or not (ci["Y"][0] > 0):
        return "none", ci
    if not (ci["M"][0] > 0):
        return "above_year", ci
    if not (ci["W"][0] > 0):
        return "above_monthly", ci
    return "above_weekly", ci


def score_cell(days: list[str], y_full: np.ndarray, Ipre: np.ndarray, Apre: np.ndarray,
               Ipost: np.ndarray | None, Apost: np.ndarray | None, rng: np.random.Generator,
               W_pre: np.ndarray | None = None, min_blocks: int = 30, min_post: int = 6):
    keep = (np.isfinite(Apre) & np.isfinite(y_full[Ipre])).sum(1) >= 18
    out = {"n_blocks": int(len(Apre)), "n_valid_blocks": int(keep.sum()), "n_missing_answers": int(np.isnan(Apre).sum())}
    if keep.sum() < min_blocks:
        return out | {"label": "undecidable", "flags": [], "tiers": None}

    Ik, Ak = Ipre[keep], Apre[keep]
    dates_k = [[days[idx] for idx in row] for row in Ik]
    W = boot_weights(rng, len(Ak), B_MAIN) if W_pre is None or W_pre.shape[1] != len(Ak) else W_pre

    pt, bt, df_rem, syy = fit_encompassing_single(y_full[Ik], Ik, dates_k, Ak, W)
    if any(np.isnan(bt[t]).mean() > 0.1 for t in TIERS):
        return out | {"label": "undecidable", "flags": [], "tiers": None}

    label, ci = gate_from_boot(bt)
    tiers_info = {t: {"point": clean_float(pt[t]), "ci": [clean_float(ci[t][0]), clean_float(ci[t][1])]} for t in TIERS}
    out["tiers"] = tiers_info
    out["label"] = label
    out["residual_sd_bp"] = {t: float(math.sqrt(syy[t].sum() / max(int(df_rem[t].sum()), 1)) * 100.0) for t in ("Y", "M", "W")}
    out["df_rem_summary"] = {t: [int(df_rem[t].min()), int(np.median(df_rem[t])), int(df_rem[t].max())] for t in ("Y", "M", "W")}

    yk = y_full[Ik]
    err_bp = np.abs(Ak - yk) * 100.0
    out["mae_bp_median"] = float(np.nanmedian(err_bp))
    out["mae_bp_mean"] = float(np.nanmean(err_bp))
    dec = [len(str(v).split(".")[1]) if "." in str(v) else 0 for v in Ak[np.isfinite(Ak)].tolist()]
    out["answer_decimals"] = {str(d): dec.count(d) for d in sorted(set(dec))}
    sub = [0, 5, 10, 15, 20]
    ra, rt = Ak[:, sub], yk[:, sub]
    okc = np.isfinite(ra).all(1) & np.isfinite(rt).all(1)
    if okc.sum() > 10:
        oq = np.array([-10, -5, 0, 5, 10.0])
        P = np.eye(5) - np.vstack([np.ones(5), oq]).T @ np.linalg.pinv(np.vstack([np.ones(5), oq]).T)
        ea, et = ra[okc] @ P, rt[okc] @ P
        den_c = math.sqrt(float((ea * ea).sum() * (et * et).sum()))
        out["rho_cd_5point"] = float((ea * et).sum() / den_c) if den_c > 1e-12 else None
    else:
        out["rho_cd_5point"] = None

    tier_map = {"above_year": "Y", "above_monthly": "M", "above_weekly": "W"}
    target_tier = tier_map.get(label)

    shifts = {}
    for sh in (125, 250, 375):
        valid_s = np.min(Ik, axis=1) - sh >= 0
        if valid_s.sum() < 2:
            shifts[str(sh)] = {"n_valid_blocks": int(valid_s.sum()), "unavailable": True}
            continue
        Is = Ik[valid_s] - sh
        As = Ak[valid_s]
        Ws = W if valid_s.all() else boot_weights(rng, int(valid_s.sum()), B_MAIN)
        ds = [[days[idx] for idx in row] for row in Is]
        ps, bs, _, _ = fit_encompassing_single(y_full[Is], Is, ds, As, Ws)
        shifts[str(sh)] = {"n_valid_blocks": int(valid_s.sum())} | {
            t: {"point": clean_float(ps[t]), "ci": [clean_float(pct(bs[t], 2.5)), clean_float(pct(bs[t], 97.5))]} for t in TIERS
        }
    out["control_shifts"] = shifts

    fake = None
    if target_tier is not None and not shifts["250"].get("unavailable"):
        s250 = shifts["250"][target_tier]
        fake = {"tier": target_tier, "n_valid_blocks": shifts["250"]["n_valid_blocks"],
                "point": s250["point"], "lower": s250["ci"][0], "ci": s250["ci"]}
    out["control_fake_date"] = fake

    post = None
    if Ipost is not None and Apost is not None and len(Ipost) > 0:
        keep_p = (np.isfinite(Apost) & np.isfinite(y_full[Ipost])).sum(1) >= 18
        if keep_p.sum() >= 2:
            Ip, Ap = Ipost[keep_p], Apost[keep_p]
            dp = [[days[idx] for idx in row] for row in Ip]
            Wp = boot_weights(rng, len(Ap), B_MAIN)
            pp, bp, _, _ = fit_encompassing_single(y_full[Ip], Ip, dp, Ap, Wp)
            post = {"n_valid_blocks": int(keep_p.sum())} | {
                t: {"point": clean_float(pp[t]), "ci": [clean_float(pct(bp[t], 2.5)), clean_float(pct(bp[t], 97.5))]} for t in TIERS
            }
            if target_tier is not None:
                post["tier"] = target_tier
                post["point"] = post[target_tier]["point"]
                post["lower"] = post[target_tier]["ci"][0]
                post["level_lower"] = post["level"]["ci"][0]
        else:
            post = {"n_valid_blocks": int(keep_p.sum()), "point": None, "lower": None, "level_lower": None}
    out["control_post_boundary"] = post

    flags = []
    if target_tier is not None:
        if fake is not None and fake["lower"] is not None and fake["lower"] > 0:
            flags.append("control_failed_fake_date")
        if post is None or post["n_valid_blocks"] < min_post:
            flags.append("post_boundary_control_untested")
        elif (
            post.get("lower") is not None
            and post["lower"] > 0
            and post.get("level_lower") is not None
            and post["level_lower"] > 0
        ):
            flags.append("control_failed_post_boundary")
    out["flags"] = flags
    out["_keep_pre"] = keep
    out["_boot"] = bt
    return out


# ---------------------------------------------------------------- subcommand: score

def cmd_score():
    t0 = time.monotonic()
    frozen.check_fixed(CANON)
    d = json.loads((CANON / "daily4.json").read_text())
    T = json.loads((CANON / "truth.json").read_text())
    days = d["days"]
    y_map = {k: np.asarray(d[k], float) for k in SERIES}

    pre = [b for b in T["blocks"] if b["period"] == "pre"]
    rec = [b for b in T["blocks"] if b["period"] == "recent"]
    idx_of = lambda bl: np.array([b["start"] for b in bl])[:, None] + np.arange(L)[None, :] if bl else None
    Ipre = idx_of(pre)

    rng = np.random.default_rng(SEED + 2)  # 20261204
    seed_rng = np.random.default_rng(20261144)
    SEEDS_100 = [int(s) for s in seed_rng.integers(1, 2**31 - 1, size=100)]
    W_cache: dict[tuple[int, int], list[np.ndarray]] = {}

    def get_W100(nb: int) -> list[np.ndarray]:
        key = (nb, B_MAIN)
        if key not in W_cache:
            W_cache[key] = [boot_weights(np.random.default_rng(s), nb, B_MAIN) for s in SEEDS_100]
        return W_cache[key]

    W20k_cache: dict[int, np.ndarray] = {}

    def get_W20k(nb: int) -> np.ndarray:
        if nb not in W20k_cache:
            W20k_cache[nb] = boot_weights(np.random.default_rng(20261145), nb, 20000)
        return W20k_cache[nb]

    res = {
        "method": "encompassing_fwl_nested_joint",
        "tiers": list(TIERS),
        "bootstrap_reps": B_MAIN,
        "seed": SEED + 2,
        "daily4_sha256": sha(CANON / "daily4.json"),
        "truth_sha256": sha(CANON / "truth.json"),
        "code_sha256": sha(Path(__file__)),
        "models": {},
    }

    models = [(t, "open") for t in frozen.OPEN] + [(m, "closed") for m in frozen.CLOSED]
    for name, kind in models:
        if kind == "open":
            ans, stats = frozen.open_answers(CANON, name)
        else:
            ans = frozen.closed_answers(CANON, name)
            stats = {"n_valid": len(ans)} if ans else {}
            ans = ans or None
        if not ans:
            continue

        m = {"kind": kind, "answers": stats, "series": {}, "country_differences": {}, "two_choice": {}}
        if kind == "closed":
            bnd = frozen.CLOSED[name][5]
            grp = {g: [b for b in rec if frozen.boundary_class(b["dates"], bnd) == g] for g in ("pre", "straddle", "post")}
            m["recent_blocks"] = {g: len(v) for g, v in grp.items()}
            post_blocks = grp["post"]
            served = set()
            for bname in list(frozen.BATCHES) + ["retry1", "retry2"]:
                f = CANON / f"answers-closed-{name}-{bname}.jsonl"
                if f.exists():
                    served |= {json.loads(l)["model"] for l in f.read_text().splitlines()}
            m["served_models"] = sorted(x for x in served if x)
        else:
            post_blocks = rec
            grp = {}

        Ipost = idx_of(post_blocks)
        A_of = lambda bl, k: np.array([[ans.get(f"{dt_s}|{k}|num", np.nan) for dt_s in b["dates"]] for b in bl], float) if bl else None

        keep_map = {}
        for k in SERIES:
            Apre = A_of(pre, k)
            Apost = A_of(post_blocks, k)
            c = score_cell(days, y_map[k], Ipre, Apre, Ipost, Apost, rng)
            keep = c.pop("_keep_pre", None)
            c.pop("_boot", None)

            if kind == "closed":
                for g in ("pre", "straddle"):
                    if len(grp[g]) >= 2:
                        Ig, Ag = idx_of(grp[g]), A_of(grp[g], k)
                        kg = (np.isfinite(Ag) & np.isfinite(y_map[k][Ig])).sum(1) >= 18
                        if kg.sum() >= 2:
                            dg = [[days[idx] for idx in row] for row in Ig[kg]]
                            pg, bg, _, _ = fit_encompassing_single(y_map[k][Ig[kg]], Ig[kg], dg, Ag[kg], boot_weights(rng, int(kg.sum()), B_MAIN))
                            c[f"recent_{g}_tiers"] = {
                                "n_valid_blocks": int(kg.sum()),
                                **{t: {"point": clean_float(pg[t]), "ci": [clean_float(pct(bg[t], 2.5)), clean_float(pct(bg[t], 97.5))]} for t in TIERS},
                            }

            if keep is not None and keep.sum() >= 30:
                Ik, Ak = Ipre[keep], Apre[keep]
                dates_k = [[days[idx] for idx in row] for row in Ik]
                ok_mat = np.isfinite(Ak) & np.isfinite(y_map[k][Ik])
                ym, ry, syy, _ = precompute_encompassing(y_map[k][Ik], Ik, dates_k, ok_mat)
                cnt = np.maximum(ok_mat.sum(1), 1)
                A0 = np.where(ok_mat, Ak, 0.0)
                am = A0.sum(1) / cnt
                sya_t = {t: residual_cross(ry[t], A0) for t in ("Y", "M", "W")}

                valid_s = np.min(Ik, axis=1) - SHIFT >= 0
                Is = Ik[valid_s] - SHIFT
                As = Ak[valid_s]
                ds = [[days[idx] for idx in row] for row in Is]
                ok_s = np.isfinite(As) & np.isfinite(y_map[k][Is])
                _, ry_s, syy_s, _ = precompute_encompassing(y_map[k][Is], Is, ds, ok_s)
                As0 = np.where(ok_s, As, 0.0)
                sya_s = {t: residual_cross(ry_s[t], As0) for t in ("Y", "M", "W")}

                def eval_W(Ws: np.ndarray):
                    w_sum = Ws.sum(1)
                    my = (Ws @ ym) / w_sum
                    ma = (Ws @ am) / w_sum
                    syy0 = (Ws @ (ym ** 2)) / w_sum - my ** 2
                    sya0 = (Ws @ (ym * am)) / w_sum - my * ma
                    bt = {"level": np.where(syy0 > 1e-12, sya0 / syy0, np.nan)}
                    for t in ("Y", "M", "W"):
                        num = Ws @ sya_t[t]
                        den = Ws @ syy[t]
                        bt[t] = np.where(den > 1e-12, num / den, np.nan)
                    lab, _ = gate_from_boot(bt)
                    fake_flag = False
                    tm = {"above_year": "Y", "above_monthly": "M", "above_weekly": "W"}.get(lab)
                    if tm is not None:
                        Wss = Ws if valid_s.all() else Ws[:, valid_s]
                        den_s = Wss @ syy_s[tm]
                        with np.errstate(divide="ignore", invalid="ignore"):
                            bs_t = np.where(den_s > 1e-12, (Wss @ sya_s[tm]) / den_s, np.nan)
                        fake_flag = bool(pct(bs_t, 2.5) > 0)
                    return lab, fake_flag

                seed_labels, seed_fakes = {}, 0
                for W_s in get_W100(len(Ak)):
                    lb, fk = eval_W(W_s)
                    seed_labels[lb] = seed_labels.get(lb, 0) + 1
                    seed_fakes += int(fk)
                lb20k, fk20k = eval_W(get_W20k(len(Ak)))
                c["seed_stability"] = {
                    "n_seeds": len(SEEDS_100),
                    "label_counts": seed_labels,
                    "fake_flag_count": seed_fakes,
                    "b20k_label": lb20k,
                    "b20k_fake_flag": fk20k,
                }

            keep_map[k] = keep
            m["series"][k] = c

        ks = [k for k in SERIES if keep_map.get(k) is not None]
        for i, k1 in enumerate(ks):
            for k2 in ks[i + 1:]:
                both = keep_map[k1] & keep_map[k2]
                if both.sum() < 30:
                    m["country_differences"][f"{k1}-{k2}"] = {"n_common_blocks": int(both.sum()), "undecidable": True}
                    continue
                Ic = Ipre[both]
                dc = [[days[idx] for idx in row] for row in Ic]
                Wc = boot_weights(rng, int(both.sum()), B_MAIN)
                p1, b1, _, _ = fit_encompassing_single(y_map[k1][Ic], Ic, dc, A_of(pre, k1)[both], Wc)
                p2, b2, _, _ = fit_encompassing_single(y_map[k2][Ic], Ic, dc, A_of(pre, k2)[both], Wc)
                diff_entry = {"n_common_blocks": int(both.sum())}
                for t in TIERS:
                    d_bt = b1[t] - b2[t]
                    diff_entry[t] = {"point": clean_float(p1[t] - p2[t]), "ci": [clean_float(pct(d_bt, 2.5)), clean_float(pct(d_bt, 97.5))]}
                m["country_differences"][f"{k1}-{k2}"] = diff_entry

        D_ref = frozen.Data(CANON)
        for k in frozen.AB_SERIES:
            m["two_choice"][k] = frozen.two_choice(D_ref, T, ans, k, rng)

        res["models"][name] = m
        summary_str = {k: (v["label"], v["flags"], v.get("seed_stability", {}).get("label_counts")) for k, v in m["series"].items()}
        print(name, summary_str, flush=True)

    res["elapsed_s"] = round(time.monotonic() - t0, 2)
    outp = RES_DIR / "encompassing-main-20261114.json"
    write_atomic(outp, res)
    print(f"Saved {outp} in {res['elapsed_s']}s")


# ---------------------------------------------------------------- subcommand: calibrate

def cmd_calibrate(sims: int = 500, boot_reps: int = 1000, out_name: str = "encompassing-calibration-20261114.json"):
    t0 = time.monotonic()
    frozen.check_fixed(CANON)
    d = json.loads((CANON / "daily4.json").read_text())
    days = d["days"]
    n_days = len(days)
    ix = np.arange(n_days, dtype=float)
    yr = np.array([x[:4] for x in days])
    mo = np.array([x[:7] for x in days])
    wk = np.array(["%d-%02d" % dt.date.fromisoformat(x).isocalendar()[:2] for x in days])
    mend = np.array([i for i in range(n_days) if i == n_days - 1 or mo[i + 1] != mo[i]])
    wend = np.array([i for i in range(n_days) if i == n_days - 1 or wk[i + 1] != wk[i]])

    y = {k: np.asarray(d[k], float) for k in SERIES}
    resp = {k: {} for k in SERIES}
    rng = np.random.default_rng(20261150)

    def hold(groups, arr, how):
        z = np.empty(n_days)
        for g in np.unique(groups):
            m = groups == g
            z[m] = arr[m][-1] if how == "close" else arr[m].mean()
        return z

    w_groups = []
    st = 0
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
        r["month_spline"] = natural_spline(ix, mend.astype(float), yk[mend])
        r["week_iso"] = np.interp(ix, wend, yk[wend])
        for p in range(5):
            kn = np.arange(p, n_days, 5)
            r[f"week_phase_{p}"] = np.interp(ix, kn, yk[kn])
        r["week_close_hold"] = hold(wk, yk, "close")
        r["week_mean_hold"] = hold(wk, yk, "mean")
        r["week_spline"] = natural_spline(ix, wend.astype(float), yk[wend])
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
        elig = [i for i in range(SHIFT + 10, n_days - L - 10) if a <= days[i] and days[i + L - 1] <= b]
        for _ in range(200):
            got = []
            for i in rng.permutation(elig):
                if all(abs(int(i) - j) >= L for j in got):
                    got.append(int(i))
                    if len(got) == n:
                        return sorted(got)
        raise RuntimeError(f"cannot fit {n} blocks")

    null_scenarios = [
        ("const_mean", "none", 0.0),
        ("pure_noise", "none", 0.0),
        ("year_mean", "none", 0.0),
        ("year_trend", "none", 0.0),
        ("month_mean", "above_year", 0.0),
        ("month_close_hold", "above_year", 0.0),
        ("month_end", "above_year", 0.0),
        ("month_spline", "above_year", 0.0),
        ("week_mean_hold", "above_monthly", 0.0),
        ("week_close_hold", "above_monthly", 0.0),
        ("week_iso", "above_monthly", 0.0),
        ("week_phase_0", "above_monthly", 0.0),
        ("week_phase_2", "above_monthly", 0.0),
        ("week_spline", "above_monthly", 0.0),
        ("biweek_end_interp", "above_monthly", 0.0),
        ("week_mean_mid_interp", "above_monthly", 0.0),
        ("every7_interp", "above_monthly", 0.0),
        ("every10_interp", "above_monthly", 0.0),
        ("week_combo_iso_mean", "above_monthly", 0.0),
        ("week_combo_phase0_2", "above_monthly", 0.0),
        ("week_iso_round_5", "above_monthly", 0.0),
        ("week_iso_ar08", "above_monthly", 0.0),
        ("week_iso", "above_monthly", 0.05),
        ("week_combo_iso_mean", "above_monthly", 0.05),
    ]
    alt_scenarios = (
        [(f"mix|week_iso|{lam}", "above_weekly", 0.0) for lam in (0.05, 0.1, 0.2, 0.3, 0.5, 0.75)]
        + [(f"mix|month_end|{lam}", "above_weekly", 0.0) for lam in (0.05, 0.1, 0.2, 0.3, 0.5, 0.75)]
        + [(f"partial|{p}", "above_weekly", 0.0) for p in (0.1, 0.3, 0.5)]
        + [("month_end_plus_events", "above_weekly", 0.0), ("month_end_plus_random30", "above_weekly", 0.0),
           ("daily", "above_weekly", 0.0), ("daily", "above_weekly", 0.05)]
    )
    all_scenarios = null_scenarios + alt_scenarios
    noises = (2, 8)
    rank = {"none": 4, "above_year": 3, "above_monthly": 2, "above_weekly": 1}

    counts = {(k, sc, nz, ms): {c: 0 for c in rank} for k in SERIES for sc, _, ms in all_scenarios for nz in noises}
    base_counts = {
        (k, sc, nz, ms): {"RES": 0, "RES-all": 0, "CD+": 0, "RW": 0, "DC": 0, "HP": 0, "single_betaW": 0}
        for k in SERIES for sc, _, ms in all_scenarios for nz in noises
    }
    post10_counts = {k: {c: 0 for c in rank} for k in SERIES}
    shift250_w_daily2 = {k: 0 for k in SERIES}
    cov_hits = {(k, ar): {t: 0 for t in TIERS} for k in SERIES for ar in (0.0, 0.8)}
    cov_joint = {(k, ar): 0 for k in SERIES for ar in (0.0, 0.8)}

    q5 = [0, 5, 10, 15, 20]
    oq5 = np.array([-10, -5, 0, 5, 10.0])
    P5 = np.eye(5) - np.vstack([np.ones(5), oq5]).T @ np.linalg.pinv(np.vstack([np.ones(5), oq5]).T)

    combos0 = [(sc, nz) for sc, _, ms in all_scenarios if ms == 0.0 for nz in noises]
    combos5 = [(sc, nz) for sc, _, ms in all_scenarios if ms == 0.05 for nz in noises]

    for sim in range(sims):
        pre_s = draw_blocks(frozen.PRE)
        rec_s = draw_blocks(frozen.RECENT)
        Ipre = np.array(pre_s)[:, None] + np.arange(L)[None, :]
        Ipost10 = np.array(rec_s[5:])[:, None] + np.arange(L)[None, :]
        Ishift = Ipre - SHIFT
        d_pre = [[days[idx] for idx in row] for row in Ipre]
        d_post10 = [[days[idx] for idx in row] for row in Ipost10]
        d_shift = [[days[idx] for idx in row] for row in Ishift]
        W_pre = boot_weights(rng, len(Ipre), boot_reps)
        W_post = boot_weights(rng, len(Ipost10), boot_reps)

        mask0 = np.ones(Ipre.shape, dtype=bool)
        mask5 = rng.random(Ipre.shape) >= 0.05
        keep5 = mask5.sum(1) >= 18
        Ipre5, mask5_k = Ipre[keep5], mask5[keep5]
        d_pre5 = [d_pre[i] for i in range(len(Ipre)) if keep5[i]]
        W_pre5 = boot_weights(rng, len(Ipre5), boot_reps)

        def eval_batch(yk, I_b, dates_b, mask_b, W_b, A_batch, resp_k, need_baselines: bool = True):
            C = A_batch.shape[0]
            ym, ry, syy, _ = precompute_encompassing(yk[I_b], I_b, dates_b, mask_b)
            cnt = np.maximum(mask_b.sum(1), 1)
            A0 = np.where(mask_b[None, :, :], A_batch, 0.0)
            Y0 = np.where(mask_b, yk[I_b], 0.0)
            am = A0.sum(2) / cnt[None, :]
            ws = W_b.sum(1)
            my = (W_b @ ym) / ws
            syy0 = (W_b @ (ym ** 2)) / ws - my ** 2
            ma = (am @ W_b.T) / ws[None, :]
            sya0 = ((ym[None, :] * am) @ W_b.T) / ws[None, :] - my[None, :] * ma
            with np.errstate(divide="ignore", invalid="ignore"):
                b0 = np.where(syy0[None, :] > 1e-12, sya0 / syy0[None, :], np.nan)
            lo0 = np.nanpercentile(b0, 2.5, axis=1)
            lowers = {"level": lo0}
            for t in ("Y", "M", "W"):
                sya = residual_cross(ry[t], A0)
                num, den = sya @ W_b.T, syy[t] @ W_b.T
                with np.errstate(divide="ignore", invalid="ignore"):
                    bb = np.where(den[None, :] > 1e-12, num / den[None, :], np.nan)
                lowers[t] = np.nanpercentile(bb, 2.5, axis=1)
            cls_l = []
            for c in range(C):
                if not (lowers["level"][c] > 0) or not (lowers["Y"][c] > 0):
                    cls_l.append("none")
                elif not (lowers["M"][c] > 0):
                    cls_l.append("above_year")
                elif not (lowers["W"][c] > 0):
                    cls_l.append("above_monthly")
                else:
                    cls_l.append("above_weekly")

            single_bw_det = lowers["W"] > 0
            if not need_baselines:
                zeros = np.zeros(C, dtype=bool)
                return cls_l, zeros, zeros, zeros, zeros, zeros, zeros, single_bw_det, (ym, ry, syy)

            res_det = np.ones(C, dtype=bool)
            for u_name in ("week_iso", "week_mean_hold"):
                U_b = np.where(mask_b, resp_k[u_name][I_b], 0.0)
                ryu = Y0 - U_b
                rau = np.where(mask_b[None, :, :], A0 - U_b[None, :, :], 0.0)
                den = np.sqrt(np.maximum(((rau ** 2).sum(2) @ W_b.T) * ((ryu ** 2).sum(1) @ W_b.T)[None, :], 0.0))
                with np.errstate(divide="ignore", invalid="ignore"):
                    rr = np.where(den > 1e-12, (np.einsum("nl,cnl->cn", ryu, rau) @ W_b.T) / den, np.nan)
                res_det &= (np.nanpercentile(rr, 2.5, axis=1) > 0)

            U_w_all = precompute_weekly_yardsticks(yk[I_b], I_b, dates_b, mask_b)
            res_all_det = np.ones(C, dtype=bool)
            for ui in range(U_w_all.shape[0]):
                U_b = U_w_all[ui]
                ryu = Y0 - U_b
                rau = np.where(mask_b[None, :, :], A0 - U_b[None, :, :], 0.0)
                den = np.sqrt(np.maximum(((rau ** 2).sum(2) @ W_b.T) * ((ryu ** 2).sum(1) @ W_b.T)[None, :], 0.0))
                with np.errstate(divide="ignore", invalid="ignore"):
                    rr = np.where(den > 1e-12, (np.einsum("nl,cnl->cn", ryu, rau) @ W_b.T) / den, np.nan)
                res_all_det &= (np.nanpercentile(rr, 2.5, axis=1) > 0)

            ok5 = mask_b[:, q5].all(1)
            rt5 = np.where(ok5[:, None], Y0[:, q5] @ P5, 0.0)
            ra5 = np.where(ok5[None, :, None], A0[:, :, q5] @ P5, 0.0)
            den_cd = np.sqrt(np.maximum(((ra5 ** 2).sum(2) @ W_b.T) * ((rt5 ** 2).sum(1) @ W_b.T)[None, :], 0.0))
            with np.errstate(divide="ignore", invalid="ignore"):
                rcd = np.where(den_cd > 1e-12, (np.einsum("nj,cnj->cn", rt5, ra5) @ W_b.T) / den_cd, np.nan)
            cd_det = np.nanpercentile(rcd, 2.5, axis=1) > 0

            ym_ref = np.where(mask_b, resp_k["year_mean"][I_b], 0.0)
            rw_y = Y0 - ym_ref
            rw_a = np.where(mask_b[None, :, :], A0 - ym_ref[None, :, :], 0.0)
            den_rw = np.sqrt(np.maximum(((rw_a ** 2).sum(2) @ W_b.T) * ((rw_y ** 2).sum(1) @ W_b.T)[None, :], 0.0))
            with np.errstate(divide="ignore", invalid="ignore"):
                rrw = np.where(den_rw > 1e-12, (np.einsum("nl,cnl->cn", rw_y, rw_a) @ W_b.T) / den_rw, np.nan)
            rw_det = np.nanpercentile(rrw, 2.5, axis=1) > 0

            # daily-change correlation: uncentred correlation of consecutive changes over adjacent answered pairs
            pair = mask_b[:, 1:] & mask_b[:, :-1]
            dy = np.where(pair, np.diff(Y0, axis=1), 0.0)
            da = np.where(pair[None, :, :], np.diff(A0, axis=2), 0.0)
            den_dc = np.sqrt(np.maximum(((da ** 2).sum(2) @ W_b.T) * ((dy ** 2).sum(1) @ W_b.T)[None, :], 0.0))
            with np.errstate(divide="ignore", invalid="ignore"):
                rdc = np.where(den_dc > 1e-12, (np.einsum("nl,cnl->cn", dy, da) @ W_b.T) / den_dc, np.nan)
            dc_det = np.nanpercentile(rdc, 2.5, axis=1) > 0

            # high-pass slope: answer deviations from a centred 5-observation moving average regressed on the
            # reference's, at block positions 2..18 whose whole window is answered
            win = np.ones(mask_b[:, 2:19].shape, dtype=bool)
            for j in range(5):
                win &= mask_b[:, j:j + 17]
            fy = np.where(win, Y0[:, 2:19] - sum(Y0[:, j:j + 17] for j in range(5)) / 5, 0.0)
            fa = np.where(win[None, :, :], A0[:, :, 2:19] - sum(A0[:, :, j:j + 17] for j in range(5)) / 5, 0.0)
            den_hp = (fy ** 2).sum(1) @ W_b.T
            with np.errstate(divide="ignore", invalid="ignore"):
                bhp = np.where(den_hp[None, :] > 1e-12, (np.einsum("nl,cnl->cn", fy, fa) @ W_b.T) / den_hp[None, :], np.nan)
            hp_det = np.nanpercentile(bhp, 2.5, axis=1) > 0

            return cls_l, res_det, res_all_det, cd_det, rw_det, dc_det, hp_det, single_bw_det, (ym, ry, syy)

        for k in SERIES:
            yk = y[k]
            resp_k = resp[k]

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
                    p = float(sc.split("|")[1])
                    base = np.where(p_masks[p], yk[Ipre], resp_k["month_end"][Ipre])
                elif sc == "week_iso_ar08":
                    A0[ci] = resp_k["week_iso"][Ipre] + ar1_noise(sd, 0.8)[Ipre]
                    continue
                else:
                    base = resp_k[sc][Ipre]
                A0[ci] = base + rng.normal(0, sd, Ipre.shape)

            cls0, res0, res_all0, cd0, rw0, dc0, hp0, sbw0, (ym_p, ry_p, syy_p) = eval_batch(yk, Ipre, d_pre, mask0, W_pre, A0, resp_k)
            for ci, (sc, nz) in enumerate(combos0):
                counts[(k, sc, nz, 0.0)][cls0[ci]] += 1
                base_counts[(k, sc, nz, 0.0)]["RES"] += int(res0[ci])
                base_counts[(k, sc, nz, 0.0)]["RES-all"] += int(res_all0[ci])
                base_counts[(k, sc, nz, 0.0)]["CD+"] += int(cd0[ci])
                base_counts[(k, sc, nz, 0.0)]["RW"] += int(rw0[ci])
                base_counts[(k, sc, nz, 0.0)]["DC"] += int(dc0[ci])
                base_counts[(k, sc, nz, 0.0)]["HP"] += int(hp0[ci])
                base_counts[(k, sc, nz, 0.0)]["single_betaW"] += int(sbw0[ci])

            A5 = np.empty((len(combos5), len(Ipre5), L))
            for ci, (sc, nz) in enumerate(combos5):
                A5[ci] = resp_k[sc][Ipre5] + rng.normal(0, nz / 100.0, Ipre5.shape)
            cls5, res5, res_all5, cd5, rw5, dc5, hp5, sbw5, _ = eval_batch(yk, Ipre5, d_pre5, mask5_k, W_pre5, A5, resp_k)
            for ci, (sc, nz) in enumerate(combos5):
                counts[(k, sc, nz, 0.05)][cls5[ci]] += 1
                base_counts[(k, sc, nz, 0.05)]["RES"] += int(res5[ci])
                base_counts[(k, sc, nz, 0.05)]["RES-all"] += int(res_all5[ci])
                base_counts[(k, sc, nz, 0.05)]["CD+"] += int(cd5[ci])
                base_counts[(k, sc, nz, 0.05)]["RW"] += int(rw5[ci])
                base_counts[(k, sc, nz, 0.05)]["DC"] += int(dc5[ci])
                base_counts[(k, sc, nz, 0.05)]["HP"] += int(hp5[ci])
                base_counts[(k, sc, nz, 0.05)]["single_betaW"] += int(sbw5[ci])

            last_v = yk[Ipost10[0, 0] - 1]
            Ap = np.full((1, len(Ipost10), L), last_v) + rng.normal(0, 0.02, (1, len(Ipost10), L))
            cpost, *_ = eval_batch(yk, Ipost10, d_post10, np.ones(Ipost10.shape, dtype=bool), W_post, Ap, resp_k, need_baselines=False)
            post10_counts[k][cpost[0]] += 1

            idx_d2 = combos0.index(("daily", 2))
            _, ry_sh, syy_sh, _ = precompute_encompassing(yk[Ishift], Ishift, d_shift, mask0)
            sya_sh = residual_cross(ry_sh["W"], A0[idx_d2])
            b_sh = (W_pre @ sya_sh) / (W_pre @ syy_sh["W"])
            if pct(b_sh, 2.5) > 0:
                shift250_w_daily2[k] += 1

            for ar in (0.0, 0.8):
                err = rng.normal(0, 0.02, n_days) if ar == 0.0 else ar1_noise(0.02, ar)
                Acov = yk[Ipre] + err[Ipre]
                am_c = Acov.mean(1)
                ws = W_pre.sum(1)
                my = (W_pre @ ym_p) / ws
                ma = (W_pre @ am_c) / ws
                syy0 = (W_pre @ (ym_p ** 2)) / ws - my ** 2
                sya0 = (W_pre @ (ym_p * am_c)) / ws - my * ma
                b_cov = {"level": sya0 / syy0}
                for t in ("Y", "M", "W"):
                    b_cov[t] = (W_pre @ residual_cross(ry_p[t], Acov)) / (W_pre @ syy_p[t])
                all_in = True
                for t in TIERS:
                    lo, hi = pct(b_cov[t], 2.5), pct(b_cov[t], 97.5)
                    in_ci = (lo <= 1.0 <= hi)
                    cov_hits[(k, ar)][t] += int(in_ci)
                    all_in &= in_ci
                cov_joint[(k, ar)] += int(all_in)

        if (sim + 1) % 50 == 0:
            print(f"cal sim {sim + 1}/{sims} elapsed {time.monotonic() - t0:.1f}s", flush=True)

    out = {
        "method": "encompassing_fwl_nested_joint",
        "sims": sims,
        "bootstrap_reps": boot_reps,
        "daily4_sha256": sha(CANON / "daily4.json"),
        "truth_sha256": sha(CANON / "truth.json"),
        "code_sha256": sha(Path(__file__)),
        "elapsed_s": round(time.monotonic() - t0, 2),
        "scenarios": {},
        "power_floor": {},
        "post10_null_non_none_rate": {k: 1.0 - post10_counts[k]["none"] / sims for k in SERIES},
        "shift250_w_daily2_rate": {k: shift250_w_daily2[k] / sims for k in SERIES},
        "coverage": {
            f"{k}|ar{ar:g}": {
                "marginal": {t: cov_hits[(k, ar)][t] / sims for t in TIERS},
                "joint": cov_joint[(k, ar)] / sims,
            }
            for k in SERIES for ar in (0.0, 0.8)
        },
    }

    for sc, exp, ms in all_scenarios:
        exp_r = rank[exp]
        key_sc = f"{sc}|miss{ms:g}"
        cells = {}
        for k in SERIES:
            for nz in noises:
                c = counts[(k, sc, nz, ms)]
                bc = base_counts[(k, sc, nz, ms)]
                det_k = sum(v for cl, v in c.items() if rank[cl] < exp_r) if exp_r > 1 else c["above_weekly"]
                cells[f"{k}|noise{nz}"] = {
                    "enc": {"rate": det_k / sims, "wilson95": wilson(det_k, sims), "classes": {cl: v / sims for cl, v in c.items()}},
                    "single_betaW": {"rate": bc["single_betaW"] / sims, "wilson95": wilson(bc["single_betaW"], sims)},
                    "RES": {"rate": bc["RES"] / sims, "wilson95": wilson(bc["RES"], sims)},
                    "RES-all": {"rate": bc["RES-all"] / sims, "wilson95": wilson(bc["RES-all"], sims)},
                    "CD+": {"rate": bc["CD+"] / sims, "wilson95": wilson(bc["CD+"], sims)},
                    "RW": {"rate": bc["RW"] / sims, "wilson95": wilson(bc["RW"], sims)},
                    "DC": {"rate": bc["DC"] / sims, "wilson95": wilson(bc["DC"], sims)},
                    "HP": {"rate": bc["HP"] / sims, "wilson95": wilson(bc["HP"], sims)},
                }
        out["scenarios"][key_sc] = {
            "expected": exp,
            "enc_mean": float(np.mean([v["enc"]["rate"] for v in cells.values()])),
            "enc_max": float(np.max([v["enc"]["rate"] for v in cells.values()])),
            "single_bw_mean": float(np.mean([v["single_betaW"]["rate"] for v in cells.values()])),
            "single_bw_max": float(np.max([v["single_betaW"]["rate"] for v in cells.values()])),
            "res_max": float(np.max([v["RES"]["rate"] for v in cells.values()])),
            "res_all_mean": float(np.mean([v["RES-all"]["rate"] for v in cells.values()])),
            "res_all_max": float(np.max([v["RES-all"]["rate"] for v in cells.values()])),
            "cd_max": float(np.max([v["CD+"]["rate"] for v in cells.values()])),
            "rw_max": float(np.max([v["RW"]["rate"] for v in cells.values()])),
            "dc_max": float(np.max([v["DC"]["rate"] for v in cells.values()])),
            "hp_max": float(np.max([v["HP"]["rate"] for v in cells.values()])),
            "cells": cells,
        }

    lams = [0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0]
    ps = [0.1, 0.3, 0.5]
    for k in SERIES:
        for nz in noises:
            pf = {}
            for base_name in ("week_iso", "month_end"):
                rates_g = []
                for lam in lams:
                    sc_key = "daily|miss0" if lam == 1.0 else f"mix|{base_name}|{lam}|miss0"
                    rates_g.append((lam, out["scenarios"][sc_key]["cells"][f"{k}|noise{nz}"]["enc"]))
                floor = None
                for idx_g, (lam, cell) in enumerate(rates_g):
                    if all(r["wilson95"][0] >= 0.80 for _, r in rates_g[idx_g:]):
                        floor = lam
                        break
                pf[f"lambda|{base_name}"] = {"floor": floor, "grid": {str(lam): c for lam, c in rates_g}}
            rates_p = [(p, out["scenarios"][f"partial|{p}|miss0"]["cells"][f"{k}|noise{nz}"]["enc"]) for p in ps]
            floor_p = None
            for idx_p, (p, cell) in enumerate(rates_p):
                if all(r["wilson95"][0] >= 0.80 for _, r in rates_p[idx_p:]):
                    floor_p = p
                    break
            pf["p|month_end"] = {"floor": floor_p, "grid": {str(p): c for p, c in rates_p}}
            out["power_floor"][f"{k}|noise{nz}"] = pf

    outp = RES_DIR / out_name
    write_atomic(outp, out)
    print(f"Saved {outp} in {out['elapsed_s']}s")


# ---------------------------------------------------------------- subcommand: robustness

def cmd_robustness():
    t0 = time.monotonic()
    frozen.check_fixed(CANON)
    d = json.loads((CANON / "daily4.json").read_text())
    T = json.loads((CANON / "truth.json").read_text())
    days = d["days"]
    y_map = {k: np.asarray(d[k], float) for k in SERIES}
    pre = [b for b in T["blocks"] if b["period"] == "pre"]
    rec = [b for b in T["blocks"] if b["period"] == "recent"]
    idx_of = lambda bl: np.array([b["start"] for b in bl])[:, None] + np.arange(L)[None, :]
    Ipre = idx_of(pre)
    rng = np.random.default_rng(20261160)

    csv_cache = Path(os.environ.get("WT1010_CSV", str(BASE_STORE / "bundesbank_wt1010.csv")))
    if not csv_cache.is_file():
        raise FileNotFoundError(f"Missing local WT1010 CSV at {csv_cache}; fetch externally before running robustness")

    out = {
        "method": "encompassing_fwl_nested_joint",
        "daily4_sha256": sha(CANON / "daily4.json"),
        "truth_sha256": sha(CANON / "truth.json"),
        "wt1010_sha256": sha(csv_cache),
        "code_sha256": sha(Path(__file__)),
    }

    # 1. German on-the-run Bund (BBSSY.D.REN.EUR.A630.000000WT1010.A) sensitivity
    txt = csv_cache.read_text()
    sep = ";" if ";" in txt.splitlines()[0] else ","
    rows_bbk = list(csv.DictReader(txt.splitlines(), delimiter=sep))
    wt_vals = {r["TIME_PERIOD"]: float(r["OBS_VALUE"]) for r in rows_bbk if r.get("OBS_VALUE") not in (None, "", "NaN", ".")}
    y_wt = np.array([wt_vals.get(day, np.nan) for day in days], float)
    common_mask = np.isfinite(y_wt) & np.isfinite(y_map["DE10Y"])
    diff_bp = (y_wt[common_mask] - y_map["DE10Y"][common_mask]) * 100.0
    wt_res = {
        "series_id": "BBSSY.D.REN.EUR.A630.000000WT1010.A",
        "wt1010_sha256": sha(csv_cache),
        "n_common_days": int(common_mask.sum()),
        "diff_bp_mean": float(diff_bp.mean()),
        "diff_bp_sd": float(diff_bp.std()),
        "daily_diff_corr": float(np.corrcoef(np.diff(y_map["DE10Y"][common_mask]), np.diff(y_wt[common_mask]))[0, 1]),
        "models": {},
    }
    models_list = [(t, "open") for t in frozen.OPEN] + [(m, "closed") for m in ("claude-opus-4-5-20251101", "gpt-5.4-mini-2026-03-17")]
    for name, kind in models_list:
        ans = frozen.open_answers(CANON, name)[0] if kind == "open" else frozen.closed_answers(CANON, name)
        post_b = [b for b in rec if frozen.boundary_class(b["dates"], frozen.CLOSED[name][5]) == "post"] if kind == "closed" else rec
        Ipost = idx_of(post_b)
        Apre = np.array([[ans.get(f"{dt_s}|DE10Y|num", np.nan) for dt_s in b["dates"]] for b in pre], float)
        Apost = np.array([[ans.get(f"{dt_s}|DE10Y|num", np.nan) for dt_s in b["dates"]] for b in post_b], float)
        c_wt = score_cell(days, y_wt, Ipre, Apre, Ipost, Apost, rng)
        c_wt.pop("_keep_pre", None)
        c_wt.pop("_boot", None)
        wt_res["models"][name] = c_wt
    out["de_wt1010_sensitivity"] = wt_res

    # 2. Japanese prompts (memory-ja-20261111)
    ja_store = BASE_STORE / "memory-ja-20261111"
    ja_models = [("llama33-70b-awq", "open"), ("gemma3-27b", "open"), ("claude-opus-4-5-20251101", "closed")]
    ja_res = {}
    for name, kind in ja_models:
        if kind == "open":
            ans_ja, _ = frozen.open_answers(ja_store, name)
            ans_en, _ = frozen.open_answers(CANON, name)
            post_b = rec
        else:
            ans_ja = frozen.closed_answers(ja_store, name)
            ans_en = frozen.closed_answers(CANON, name)
            post_b = [b for b in rec if frozen.boundary_class(b["dates"], frozen.CLOSED[name][5]) == "post"]
        Ipost = idx_of(post_b)
        ja_res[name] = {}
        for k in SERIES:
            A_ja = np.array([[ans_ja.get(f"{dt_s}|{k}|num", np.nan) for dt_s in b["dates"]] for b in pre], float)
            A_en = np.array([[ans_en.get(f"{dt_s}|{k}|num", np.nan) for dt_s in b["dates"]] for b in pre], float)
            Apost = np.array([[ans_ja.get(f"{dt_s}|{k}|num", np.nan) for dt_s in b["dates"]] for b in post_b], float)
            c_ja = score_cell(days, y_map[k], Ipre, A_ja, Ipost, Apost, rng)
            c_ja.pop("_keep_pre", None)
            c_ja.pop("_boot", None)
            both = (np.isfinite(A_ja).sum(1) >= 18) & (np.isfinite(A_en).sum(1) >= 18)
            diff_je = {"n_common_blocks": int(both.sum())}
            if both.sum() >= 30:
                Ic = Ipre[both]
                dc = [[days[idx] for idx in row] for row in Ic]
                Wc = boot_weights(rng, int(both.sum()), B_MAIN)
                pj, bj, _, _ = fit_encompassing_single(y_map[k][Ic], Ic, dc, A_ja[both], Wc)
                pe, be, _, _ = fit_encompassing_single(y_map[k][Ic], Ic, dc, A_en[both], Wc)
                for t in TIERS:
                    df_b = bj[t] - be[t]
                    diff_je[t] = {"point": clean_float(pj[t] - pe[t]), "ci": [clean_float(pct(df_b, 2.5)), clean_float(pct(df_b, 97.5))]}
            c_ja["ja_minus_en"] = diff_je
            ja_res[name][k] = c_ja
    out["japanese_prompts"] = ja_res

    # 3. Repeated US10Y generations (Opus 4.5: primary + repeat1 + r2 + r3)
    rep_stores = [
        ("primary", CANON),
        ("repeat1", BASE_STORE / "memory-repeat-us10y-20261111"),
        ("repeat2", BASE_STORE / "memory-repeat-us10y-r2-20261111"),
        ("repeat3", BASE_STORE / "memory-repeat-us10y-r3-20261111"),
    ]
    post_opus = [b for b in rec if frozen.boundary_class(b["dates"], frozen.CLOSED["claude-opus-4-5-20251101"][5]) == "post"]
    Ipost_opus = idx_of(post_opus)
    rep_res = {}
    A_rep_map = {}
    for rname, st_path in rep_stores:
        ans_r = frozen.closed_answers(st_path, "claude-opus-4-5-20251101")
        A_r = np.array([[ans_r.get(f"{dt_s}|US10Y|num", np.nan) for dt_s in b["dates"]] for b in pre], float)
        Apost_r = np.array([[ans_r.get(f"{dt_s}|US10Y|num", np.nan) for dt_s in b["dates"]] for b in post_opus], float)
        A_rep_map[rname] = A_r
        cr = score_cell(days, y_map["US10Y"], Ipre, A_r, Ipost_opus, Apost_r, rng)
        cr.pop("_keep_pre", None)
        cr.pop("_boot", None)
        rep_res[rname] = cr
    Wc_rep = boot_weights(rng, len(pre), B_MAIN)
    d_pre = [[days[idx] for idx in row] for row in Ipre]
    p_pri, b_pri, _, _ = fit_encompassing_single(y_map["US10Y"][Ipre], Ipre, d_pre, A_rep_map["primary"], Wc_rep)
    rep_diffs = {}
    for rname in ("repeat1", "repeat2", "repeat3"):
        p_o, b_o, _, _ = fit_encompassing_single(y_map["US10Y"][Ipre], Ipre, d_pre, A_rep_map[rname], Wc_rep)
        rep_diffs[f"{rname}_minus_primary"] = {
            t: {"point": clean_float(p_o[t] - p_pri[t]), "ci": [clean_float(pct(b_o[t] - b_pri[t], 2.5)), clean_float(pct(b_o[t] - b_pri[t], 97.5))]}
            for t in TIERS
        }
    out["opus_us10y_repeats"] = {"runs": rep_res, "contrasts": rep_diffs}

    # 4. Synthetic rounding ablation on fixed evaluation dates
    rnd_res = {}
    for k in SERIES:
        yk = y_map[k][Ipre]
        for step_bp in (0.0, 0.1, 1.0, 5.0, 10.0):
            Ar = yk if step_bp == 0.0 else np.round(yk / (step_bp / 100.0)) * (step_bp / 100.0)
            cr = score_cell(days, y_map[k], Ipre, Ar, None, None, rng)
            cr.pop("_keep_pre", None)
            cr.pop("_boot", None)
            rnd_res[f"{k}|step{step_bp:g}"] = {"label": cr["label"], "tiers": cr["tiers"], "mae_bp_median": cr["mae_bp_median"]}
    out["rounding_ablation"] = rnd_res

    # 5. Period split (2011-2016 vs 2017-2022) & descriptive residual SD per tier (bp)
    per_res = {}
    for k in SERIES:
        _, _, syy_all, df_all = precompute_encompassing(y_map[k][Ipre], Ipre, d_pre, np.ones(Ipre.shape, dtype=bool))
        per_res[k] = {
            "full_pre_residual_sd_bp": {t: float(math.sqrt(syy_all[t].sum() / df_all[t].sum()) * 100.0) for t in ("Y", "M", "W")},
            "full_pre_level_sd_bp": float(y_map[k][Ipre].mean(1).std() * 100.0),
            "periods": {},
        }
        for p_label, lo, hi in (("2011-2016", 2011, 2016), ("2017-2022", 2017, 2022)):
            sub_i = np.array([i for i, b in enumerate(pre) if lo <= int(b["dates"][10][:4]) <= hi])
            _, _, syy_s, df_s = precompute_encompassing(y_map[k][Ipre[sub_i]], Ipre[sub_i], [d_pre[i] for i in sub_i], np.ones((len(sub_i), L), dtype=bool))
            per_res[k]["periods"][p_label] = {
                "n_blocks": int(len(sub_i)),
                "residual_sd_bp": {t: float(math.sqrt(syy_s[t].sum() / df_s[t].sum()) * 100.0) for t in ("Y", "M", "W")},
            }
        bvar = np.var(y_map[k][Ipre], axis=1)
        drop_n = max(1, int(round(0.10 * len(pre))))
        trim_i = np.sort(np.argsort(bvar)[:-drop_n])
        _, _, syy_tr, df_tr = precompute_encompassing(y_map[k][Ipre[trim_i]], Ipre[trim_i], [d_pre[i] for i in trim_i], np.ones((len(trim_i), L), dtype=bool))
        per_res[k]["trimmed_top10pct_var"] = {
            "n_blocks": int(len(trim_i)),
            "n_dropped": int(drop_n),
            "residual_sd_bp": {t: float(math.sqrt(syy_tr[t].sum() / df_tr[t].sum()) * 100.0) for t in ("Y", "M", "W")},
        }
    out["series_variation"] = per_res

    # 6. Subperiod (2011-2016, 2017-2022) & top-10%-variance-excluded continuous tier profiles
    all_models_list = [(t, "open") for t in frozen.OPEN] + [(m, "closed") for m in ("claude-opus-4-5-20251101", "gpt-5.4-mini-2026-03-17")]
    sub_res = {}
    for name, kind in all_models_list:
        ans = frozen.open_answers(CANON, name)[0] if kind == "open" else frozen.closed_answers(CANON, name)
        sub_res[name] = {}
        for k in SERIES:
            A_full = np.array([[ans.get(f"{dt_s}|{k}|num", np.nan) for dt_s in b["dates"]] for b in pre], float)
            bvar = np.var(y_map[k][Ipre], axis=1)
            drop_n = max(1, int(round(0.10 * len(pre))))
            subsets = {
                "2011-2016": np.array([i for i, b in enumerate(pre) if 2011 <= int(b["dates"][10][:4]) <= 2016]),
                "2017-2022": np.array([i for i, b in enumerate(pre) if 2017 <= int(b["dates"][10][:4]) <= 2022]),
                "trim_top10pct_var": np.sort(np.argsort(bvar)[:-drop_n]),
            }
            sub_res[name][k] = {}
            for sname, s_idx in subsets.items():
                Is, As = Ipre[s_idx], A_full[s_idx]
                ks = (np.isfinite(As) & np.isfinite(y_map[k][Is])).sum(1) >= 18
                Ik, Ak = Is[ks], As[ks]
                dk = [[days[idx] for idx in row] for row in Ik]
                Wk = boot_weights(rng, len(Ak), B_MAIN)
                pt_s, bt_s, _, _ = fit_encompassing_single(y_map[k][Ik], Ik, dk, Ak, Wk)
                gate_s, _ = gate_from_boot(bt_s) if ks.sum() >= 30 else ("undecidable", None)
                sub_res[name][k][sname] = {
                    "n_blocks": int(len(s_idx)),
                    "n_valid_blocks": int(ks.sum()),
                    "gate_if_ge30": gate_s,
                    "tiers": {
                        t: {"point": clean_float(pt_s[t]), "ci": [clean_float(pct(bt_s[t], 2.5)), clean_float(pct(bt_s[t], 97.5))]}
                        for t in TIERS
                    },
                }
    out["subperiod_and_trimmed_profiles"] = sub_res

    out["elapsed_s"] = round(time.monotonic() - t0, 2)
    outp = RES_DIR / "encompassing-robustness-20261114.json"
    write_atomic(outp, out)
    print(f"Saved {outp} in {out['elapsed_s']}s")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "score":
        cmd_score()
    elif cmd == "calibrate":
        sims = int(sys.argv[2]) if len(sys.argv) > 2 else 500
        cmd_calibrate(sims=sims)
    elif cmd == "calibrate-dc":
        # same samples and seed as "calibrate"; adds the daily-change correlation and high-pass slope, written to a separate file
        cmd_calibrate(sims=500, out_name="encompassing-calibration-dc-20261124.json")
    elif cmd == "robustness":
        cmd_robustness()
    else:
        raise SystemExit(f"Unknown command: {cmd}")
