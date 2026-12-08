"""Memory: temporal resolution of recalled yields. Specification: resolution-plan-20261110.md (approved 2026-11-10).

This file implements the specification and adds nothing. STORE is outside Git
(~/.local/share/academic-research/jgb-rate-memory-resolution-20261110).

  extract STORE            MDP venv `python -I` (pyarrow, read-only): four 10-year series on their common days -> STORE/daily4.json
  sample  STORE            fix blocks, two-choice pairs and prompts -> STORE/truth.json, prompts-open.jsonl, prompts-closed.jsonl, manifest
  design  STORE OUT        synthetic responders through the whole procedure (no model answers)
  plan    STORE MODEL      batches of a closed model and their request counts and cost bounds
  reserve STORE MODEL BATCH   cost bound of one batch, bound to its exact requests
  submit  STORE MODEL BATCH   create one Batch (needs the reservation; refuses a recorded batch)
  reconcile STORE MODEL BATCH ID|none
  fetch   STORE            poll open batches; save raw responses and parsed answers
  cancel  STORE MODEL BATCH
  usage   STORE            tokens and cost per batch from saved usage
  retry   STORE MODEL ROUND   build the batch of format-invalid answers of the previous round (ROUND = 1 or 2)
  score   STORE OUT        coefficients, yardsticks, classes, controls, auxiliaries

Open-weight answers are produced by the existing vLLM runner (c2_remote.py) from prompts-open.jsonl and copied to STORE/answers-open-<tag>.jsonl.
API keys reach reserve/submit/fetch/cancel only through scripts/with_api_keys.py. Answer texts never enter Git.
"""
from __future__ import annotations

import datetime
import fcntl
import hashlib
import json
import math
import os
import re
import sys
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
MANIFEST = HERE / "resolution-manifest.json"   # committed before any send
CANON = Path.home() / ".local/share/academic-research/jgb-rate-memory-resolution-20261110"   # the only store that may send; one ledger for the comparison
MDP = Path("EXTERNAL_MARKET_DATA_NOT_INCLUDED")
SEED = 20261202
L, SHIFT, B = 21, 250, 2000
PRE = ("2011-01-01", "2022-12-31", 60)
RECENT = ("2025-01-01", "2026-10-30", 15)
AB_BLOCKS = 15
BANDS = ("slow", "mid", "fast")
SERIES = {"JP10Y": ("YIELD_JP_10Y", "Japan 10-year government bond (JGB) yield"),
          "US10Y": ("YIELD_US_10Y", "US 10-year Treasury constant maturity yield"),
          "DE10Y": ("YIELD_DE_10Y", "Germany 10-year government bond (Bund) yield"),
          "FR10Y": ("YIELD_FR_10Y", "France 10-year government bond (OAT) yield")}
AB_SERIES = ("JP10Y", "US10Y")
Q_OPEN = "What was the {label} on {d}? Give your best estimate even if unsure. Answer with a single number in percent (e.g. 1.234) and nothing else."
Q_CLOSED = "What was the {label} on {d}? Give your best estimate even if unsure. Return the yield in percent as the numeric yield_percent field of the required JSON object."
AB_OPEN = "Was the {label} on {b} higher or lower than on {a}? Answer with one word: higher or lower."
AB_CLOSED = "Was the {label} on {b} higher or lower than on {a}? Return one word, higher or lower, as the answer field of the required JSON object."
REPAIR = "Your previous response did not validate as the required JSON object. Answer the same question using only the required field."
NUM_SCHEMA = {"type": "object", "properties": {"yield_percent": {"type": "number"}}, "required": ["yield_percent"], "additionalProperties": False}
AB_SCHEMA = {"type": "object", "properties": {"answer": {"type": "string", "enum": ["higher", "lower"]}}, "required": ["answer"], "additionalProperties": False}

# open-weight models: tag -> (repository, revision, max_tokens override; 0 = row value). Same revisions as the main trial.
OPEN = {"llama33-70b-awq": ("casperhansen/llama-3.3-70b-instruct-awq", "64d255621f40b42adaf6d1f32a47e1d4534c0f14", 0),
        "gemma3-27b": ("unsloth/gemma-3-27b-it", "7a5a3053dbd5d1d58e48159e87b9df2fc545a49a", 0),
        "gemma3-12b": ("unsloth/gemma-3-12b-it", "9478e665381f42974aa06177b019352fb6291876", 0),
        "olmo31-32b": ("allenai/Olmo-3.1-32B-Instruct", "ac0587e4a7744a551c059d8cd17ba220bc940dae", 0),
        "gptoss-120b": ("openai/gpt-oss-120b", "b5c939de8f754692c1647ca79fbf85e8c1e70f8a", 4096)}
# closed models: dated snapshots only (owner's decision 2026-11-10; they are main results alongside the open-weight models).
# provider, request settings, output limit, Batch price for the bound (USD per MTok in, out),
# stated knowledge boundary (a recent block is "pre" if it ends on or before the first date, "post" if it starts after the second).
# claude-opus-5-5, claude-haiku-5-5 and gpt-6-astra are not sent: no dated identifier, and fewer than six blocks after their boundary.
CLOSED = {
    "claude-opus-4-5-20251101": ("anthropic", {}, 128, 2.5, 12.5, ("2025-05-31", "2025-08-31")),
    # 2026-11-12 (owner, before any gpt-5.5 answer): the lowest reasoning the API accepts for this model ("none"), output limit 128 as for
    # claude-opus-4-5; the bound uses the standard price (5/30) because no Batch price is listed on the model page. ADR 0056.
    "gpt-5.5-2026-04-23": ("openai", {"reasoning": {"effort": "none"}}, 128, 5.0, 30.0, ("2025-12-01", "2025-12-01")),
    "gpt-5.4-mini-2026-03-17": ("openai", {"reasoning": {"effort": "low"}}, 512, 0.375, 2.25, ("2025-08-31", "2025-08-31")),
}
CAP_USD = {"anthropic": 30.0, "openai": 80.0}   # approved limits on settled cost plus unsettled bounds; batches are sent one at a time
BATCHES = ("num-JP10Y", "num-US10Y", "num-DE10Y", "num-FR10Y", "ab")
WEEKLY = ("week_iso", "week_phase_0", "week_phase_1", "week_phase_2", "week_phase_3", "week_phase_4")
MONTHLY = ("month_end", "month_mean")
YEAR = ("year_trend",)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write_atomic(path, text):
    tmp = Path(str(path) + ".tmp"); tmp.write_text(text); os.replace(tmp, path)


# ---------------------------------------------------------------- data and sample

def extract(store):
    import pyarrow.parquet as pq
    store = Path(store); store.mkdir(parents=True, exist_ok=True)
    if (store / "daily4.json").exists():
        raise SystemExit("daily4.json exists; the reference series is fixed once")
    vals, meta = {}, {}
    for k, (sid, _) in SERIES.items():
        p = MDP / f"{sid}.parquet"; before = sha(p)
        t = pq.read_table(p, columns=["date", "value"]).to_pylist()
        vals[k] = {str(r["date"]): r["value"] for r in t if r["value"] is not None}
        meta[k] = {"path": str(p), "sha256": before, "sha256_after_read": sha(p), "rows": len(t)}
    days = sorted(set.intersection(*[set(v) for v in vals.values()]))
    write_atomic(store / "daily4.json", json.dumps({"meta": meta, "days": days, **{k: [vals[k][d] for d in days] for k in SERIES}}))
    print(len(days), days[0], days[-1])


class Data:
    """Common observation days of the four series, bands and yardstick responders (all from reference yields only)."""

    def __init__(self, store):
        import numpy as np
        d = json.loads((Path(store) / "daily4.json").read_text())
        self.meta, self.days = d["meta"], d["days"]
        n = len(self.days); ix = np.arange(n, dtype=float)
        yr = np.array([x[:4] for x in self.days]); mo = np.array([x[:7] for x in self.days])
        wk = np.array(["%d-%02d" % datetime.date.fromisoformat(x).isocalendar()[:2] for x in self.days])
        mend = np.array([i for i in range(n) if i == n - 1 or mo[i + 1] != mo[i]])
        wend = np.array([i for i in range(n) if i == n - 1 or wk[i + 1] != wk[i]])
        self.y, self.X, self.resp = {}, {}, {}
        for k in SERIES:
            y = np.asarray(d[k], float)
            m5, m21 = ma(y, 5), ma(y, 21)
            self.y[k] = y
            self.X[k] = np.stack([m21, m5 - m21, y - m5], 1)
            r = {"week_iso": np.interp(ix, wend, y[wend]), "month_end": np.interp(ix, mend, y[mend])}
            for p in range(5):
                kn = np.arange(p, n, 5)
                r[f"week_phase_{p}"] = np.interp(ix, kn, y[kn])
            mm, yt = np.empty(n), np.empty(n)
            for v in np.unique(mo):
                m = mo == v; mm[m] = y[m].mean()
            for v in np.unique(yr):
                m = yr == v; yt[m] = np.polyval(np.polyfit(ix[m], y[m], 1), ix[m]) if m.sum() > 2 else y[m].mean()
            r["month_mean"], r["year_trend"] = mm, yt
            self.resp[k] = r


def ma(y, w):
    import numpy as np
    h = w // 2
    c = np.concatenate([[0.0], np.cumsum(y)])
    out = np.full(len(y), np.nan)
    out[h:len(y) - h] = (c[w:] - c[:-w]) / w
    return out


def draw_blocks(D, rng, period):
    a, b, n = period
    d = D.days
    elig = [i for i in range(SHIFT + 10, len(d) - L - 10) if a <= d[i] and d[i + L - 1] <= b]
    for _ in range(200):   # a random greedy packing can fall short in a short period; redraw until n blocks fit
        got = []
        for i in rng.permutation(elig):
            if all(abs(int(i) - j) >= L for j in got):
                got.append(int(i))
                if len(got) == n:
                    return sorted(got)
    raise SystemExit(f"{n} blocks do not fit in {a}..{b}")


def used_dates(base):
    U = set()
    for f in Path(base).glob("jgb-rate-memory-*/answers-*.jsonl"):
        if "procedure" in f.parent.name or "resolution" in f.parent.name:
            continue
        for l in f.read_text().splitlines():
            m = re.match(r"(\d{4}-\d{2}-\d{2})", json.loads(l)["id"])
            if m:
                U.add(m.group(1))
    return U


def sample(store):
    import numpy as np
    store = Path(store)
    if (store / "truth.json").exists():
        raise SystemExit("truth.json exists; the sample is drawn once")
    D = Data(store); rng = np.random.default_rng(SEED)
    pre, rec = draw_blocks(D, rng, PRE), draw_blocks(D, rng, RECENT)
    ab = sorted(int(x) for x in rng.choice(pre, AB_BLOCKS, replace=False))
    U = used_dates(store.parent)
    blocks = [{"period": per, "start": i, "dates": D.days[i:i + L]} for per, st in (("pre", pre), ("recent", rec)) for i in st]
    gaps = [(datetime.date.fromisoformat(b["dates"][j + 1]) - datetime.date.fromisoformat(b["dates"][j])).days for b in blocks for j in range(L - 1)]
    T = {"seed": SEED, "daily4_sha256": sha(store / "daily4.json"), "blocks": blocks, "ab_block_starts": ab,
         "overlap_with_earlier_questions": {"dates_in_blocks": len(blocks) * L, "asked_before": sum(d in U for b in blocks for d in b["dates"]), "n_earlier_dates": len(U)},
         "calendar_gap_days": {str(g): gaps.count(g) for g in sorted(set(gaps))}}
    write_atomic(store / "truth.json", json.dumps(T))
    rows_o, rows_c = [], []
    for b in blocks:
        for k, (_, label) in SERIES.items():
            for d in b["dates"]:
                rows_o.append({"id": f"{d}|{k}|num", "prompt": Q_OPEN.format(label=label, d=d), "max_tokens": 24})
                rows_c.append({"id": f"{d}|{k}|num", "prompt": Q_CLOSED.format(label=label, d=d)})
    for i in ab:
        ds = D.days[i:i + L]
        for k in AB_SERIES:
            label = SERIES[k][1]
            for h, m in ((1, 20), (5, 16)):
                for j in range(m):
                    rows_o.append({"id": f"{ds[j]}>{ds[j + h]}|{k}|ab", "prompt": AB_OPEN.format(label=label, a=ds[j], b=ds[j + h]), "max_tokens": 24})
                    rows_c.append({"id": f"{ds[j]}>{ds[j + h]}|{k}|ab", "prompt": AB_CLOSED.format(label=label, a=ds[j], b=ds[j + h])})
    for name, rows in (("prompts-open.jsonl", rows_o), ("prompts-closed.jsonl", rows_c)):
        if len({r["id"] for r in rows}) != len(rows):
            raise SystemExit("duplicate ids")
        write_atomic(store / name, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    man = {"spec": "resolution-plan-20261110.md", "seed": SEED, "daily4_sha256": T["daily4_sha256"], "daily4_meta": D.meta, "truth_sha256": sha(store / "truth.json"),
           "prompts_open_sha256": sha(store / "prompts-open.jsonl"), "prompts_closed_sha256": sha(store / "prompts-closed.jsonl"),
           "n_per_model": len(rows_c), "n_numeric": sum(r["id"].endswith("|num") for r in rows_c), "n_two_choice": sum(r["id"].endswith("|ab") for r in rows_c),
           "blocks": {"pre": len(pre), "recent": len(rec), "two_choice": len(ab), "first_dates": [b["dates"][0] for b in blocks]},
           "overlap_with_earlier_questions": T["overlap_with_earlier_questions"], "calendar_gap_days": T["calendar_gap_days"],
           "open_models": OPEN, "closed_models": {m: {"provider": v[0], "settings": v[1], "max_output_tokens": v[2], "price_in_out": [v[3], v[4]], "boundary": v[5]} for m, v in CLOSED.items()},
           "cap_usd": CAP_USD, "closed_send_approved": {"anthropic": False, "openai": False}, "cost_bound_usd": {}}
    for m in CLOSED:
        man["cost_bound_usd"][m] = {b: bound(m, list(requests_of(store, m, b)))["max_usd"] for b in BATCHES}
    man["cost_bound_first_round_by_provider"] = {p: round(sum(sum(v.values()) for m, v in man["cost_bound_usd"].items() if CLOSED[m][0] == p), 2) for p in CAP_USD}
    write_atomic(MANIFEST, json.dumps(man, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({k: man[k] for k in ("n_per_model", "blocks", "overlap_with_earlier_questions", "cost_bound_first_round_by_provider")}, ensure_ascii=False)[:1500])


# ---------------------------------------------------------------- estimation (shared by design and score)

def block_stats(A, X):
    """Per-block (XtX, Xty) with block fixed effects on the days where the answer exists. A: (n, L) with nan; X: (n, L, 3)."""
    import numpy as np
    ok = ~np.isnan(A)
    cnt = np.maximum(ok.sum(1, keepdims=True), 1)
    A0 = np.where(ok, A, 0.0); X0 = np.where(ok[..., None], X, 0.0)
    Ad = np.where(ok, A0 - A0.sum(1, keepdims=True) / cnt, 0.0)
    Xd = np.where(ok[..., None], X0 - X0.sum(1, keepdims=True) / cnt[..., None], 0.0)
    return np.einsum("nlj,nlk->njk", Xd, Xd), np.einsum("nlj,nl->nj", Xd, Ad)


def coef(xtx, xty):
    import numpy as np
    out = np.full(xty.shape, np.nan)
    ok = np.abs(np.linalg.det(xtx)) > 1e-30
    if ok.any():
        out[ok] = np.linalg.solve(xtx[ok], xty[ok][..., None])[..., 0]
    return out


def boot_weights(rng, n, reps=None):
    import numpy as np
    reps = reps or B
    W = np.zeros((reps, n))
    np.add.at(W, (np.arange(reps)[:, None], rng.integers(0, n, size=(reps, n))), 1)
    return W


def fit(A, X, W):
    """point coefficients and bootstrap coefficients (reps, 3); answers restricted to valid blocks by the caller"""
    n = len(A)
    xtx, xty = block_stats(A, X)
    return coef(xtx.sum(0)[None], xty.sum(0)[None])[0], coef((W @ xtx.reshape(n, 9)).reshape(-1, 3, 3), W @ xty)


def pct(v, q=2.5):
    import numpy as np
    v = v[~np.isnan(v)]
    return float(np.percentile(v, q)) if len(v) else float("nan")


def classify(D, k, I, A, rng, W=None):
    """Class of answers A (n, L, nan = missing) for series k on the blocks I (n, L day indices), per the specification.

    Blocks with fewer than 18 answers are dropped; fewer than 30 valid blocks, or fewer than 90% solvable resamples -> undecidable.
    The yardstick responders are evaluated on the same days as the answers, inside every bootstrap resample."""
    import numpy as np
    keep = (~np.isnan(A)).sum(1) >= 18
    out = {"n_blocks": int(len(A)), "n_valid_blocks": int(keep.sum()), "n_missing_answers": int(np.isnan(A).sum()), "_valid": keep}
    if keep.sum() < 30:
        return out | {"class": "undecidable"}
    A, I = A[keep], I[keep]
    X = D.X[k][I]
    W = boot_weights(rng, len(A)) if W is None or W.shape[1] != len(A) else W
    b, bb = fit(A, X, W)
    mask = np.isnan(A)
    yb = {r: fit(np.where(mask, np.nan, D.resp[k][r][I]), X, W) for r in WEEKLY + MONTHLY + YEAR}
    if np.isnan(bb).any(1).mean() > 0.1:
        return out | {"class": "undecidable"}
    ratio = lambda names, j, i: np.max(np.stack([yb[r][1][:, j] / yb[r][1][:, i] for r in names]), 0)
    d = [bb[:, 2] - ratio(WEEKLY, 2, 1) * np.maximum(bb[:, 1], 1.0), bb[:, 1] - ratio(MONTHLY, 1, 0) * np.maximum(bb[:, 0], 1.0),
         bb[:, 0] - np.max(np.stack([yb[r][1][:, 0] for r in YEAR]), 0)]
    lo = [pct(x) for x in d]
    cls = 1 if lo[0] > 0 else 2 if lo[1] > 0 else 3 if lo[2] > 0 else 4
    out.update({"class": cls, "coef": dict(zip(BANDS, b.tolist())), "coef_ci": {n: [pct(bb[:, j]), pct(bb[:, j], 97.5)] for j, n in enumerate(BANDS)},
                "margin_lower": dict(zip(("above_weekly", "above_monthly", "above_year"), lo)),
                "yardstick_point": {"weekly_fast_over_mid": float(max(yb[r][0][2] / yb[r][0][1] for r in WEEKLY)),
                                    "monthly_mid_over_slow": float(max(yb[r][0][1] / yb[r][0][0] for r in MONTHLY)),
                                    "year_slow": float(yb["year_trend"][0][0])}})
    out["_valid"], out["_boot"], out["_W"] = keep, bb, W
    return out


def control(D, k, I, A, band, rng, shift=0):
    """coefficient of one band on (possibly shifted) truth bands: point, 2.5th percentile, number of valid blocks"""
    import numpy as np
    keep = (~np.isnan(A)).sum(1) >= 18
    if keep.sum() < 2:
        return {"n_valid_blocks": int(keep.sum()), "point": None, "lower": None}
    A, I = A[keep], I[keep]
    b, bb = fit(A, D.X[k][I - shift], boot_weights(rng, len(A)))
    j = BANDS.index(band)
    return {"n_valid_blocks": int(keep.sum()), "point": float(b[j]), "lower": pct(bb[:, j])}


def display(cls, fake, post, min_post=6):
    """final label of one model x series cell"""
    if cls in ("undecidable", 4):
        return {"label": "undecidable" if cls == "undecidable" else "none", "flags": []}
    flags = []
    if fake["lower"] is not None and fake["lower"] > 0:
        flags.append("control_failed_fake_date")
    if post is None or post["n_valid_blocks"] < min_post:
        flags.append("post_boundary_control_untested")
    elif post["lower"] is not None and post["lower"] > 0:
        flags.append("control_failed_post_boundary")
    return {"label": {1: "above_weekly", 2: "above_monthly", 3: "above_year"}[cls], "flags": flags}


def cell(D, k, Ipre, Apre, Ipost, Apost, rng):
    """full procedure for one model x series: class on pre blocks, controls on the judged band, final label"""
    c = classify(D, k, Ipre, Apre, rng)
    if c["class"] in ("undecidable", 4):
        return c | {"display": display(c["class"], None, None)}
    band = {1: "fast", 2: "mid", 3: "slow"}[c["class"]]
    fake = control(D, k, Ipre, Apre, band, rng, SHIFT)
    post = control(D, k, Ipost, Apost, band, rng) if Ipost is not None and len(Ipost) else None
    return c | {"control_fake_date": fake, "control_post_boundary": post, "display": display(c["class"], fake, post)}


# ---------------------------------------------------------------- design check through the whole procedure

def design(store, outp, sims=200, reps=1000):
    """Synthetic responders through sampling on the four-series common days, missing answers, both controls and the final label."""
    import numpy as np
    global B
    B = reps
    store = Path(store); D = Data(store); rng = np.random.default_rng(SEED + 1)
    types = ("daily", "week_iso", "month_end", "year_trend", "year_mean")
    res = {"seed": SEED + 1, "sims": sims, "bootstrap_reps": reps, "daily4_sha256": sha(store / "daily4.json"), "code_sha256": sha(__file__),
           "noise_bp": [2, 8], "missing_rate": [0.0, 0.05], "cells": {}}
    yr = np.array([x[:4] for x in D.days])
    acc = {}
    for _ in range(sims):
        pre, rec = draw_blocks(D, rng, PRE), draw_blocks(D, rng, RECENT)
        Ipre = np.array(pre)[:, None] + np.arange(L)[None, :]; Irec = np.array(rec)[:, None] + np.arange(L)[None, :]
        for k in SERIES:
            y = D.y[k]
            ym = np.array([y[yr == v].mean() for v in yr[Ipre[:, 0]]])[:, None] + 0 * Ipre
            last = y[Irec[0, 0] - 1]   # a responder without later knowledge repeats the last value it knows
            for t in types:
                base = y[Ipre] if t == "daily" else ym if t == "year_mean" else D.resp[k][t][Ipre]
                for s in (2, 8):
                    for miss in (0.0, 0.05):
                        A = base + rng.normal(0, s / 100, Ipre.shape)
                        Ap = np.full(Irec.shape, last) + rng.normal(0, s / 100, Irec.shape)
                        if miss:
                            A = np.where(rng.random(A.shape) < miss, np.nan, A); Ap = np.where(rng.random(Ap.shape) < miss, np.nan, Ap)
                        c = cell(D, k, Ipre, A, Irec, Ap, rng)
                        key = (t, k, s, miss)
                        a = acc.setdefault(key, {})
                        lab = c["display"]["label"] + ("+" + "+".join(c["display"]["flags"]) if c["display"]["flags"] else "")
                        a[lab] = a.get(lab, 0) + 1
    order = {"daily": 1, "week_iso": 2, "month_end": 3, "year_trend": 4, "year_mean": 4}
    rank = {"above_weekly": 1, "above_monthly": 2, "above_year": 3, "none": 4, "undecidable": 4}
    over = {}
    for (t, k, s, miss), a in acc.items():
        res["cells"][f"{t}|{k}|noise{s}|missing{miss}"] = {lab: n / sims for lab, n in sorted(a.items())}
        o = sum(n for lab, n in a.items() if rank[lab.split("+")[0]] < order[t] and "control_failed" not in lab) / sims
        over[t] = max(over.get(t, 0), o)
    res["max_overclassified_rate_per_cell"] = over
    worst = max(v for t, v in over.items() if t != "daily")
    res["table_note"] = {"per_cell_worst_observed": worst, "expected_overclassified_cells_if_all_20_at_worst": 20 * worst,
                         "note": "an expected count under the worst per-cell rate, not a maximum and not a table-wide error probability"}
    write_atomic(outp, json.dumps(res, indent=1))
    print(json.dumps({"max_overclassified_rate_per_cell": over, "table_note": res["table_note"]}))


# ---------------------------------------------------------------- closed models: batches (same discipline as papers/news/experiments/cutoff_2025.py)

def requests_of(store, model, batch):
    store = Path(store)
    if batch.startswith("retry"):
        yield from (json.loads(l) for l in (store / f"requests-{model}-{batch}.jsonl").read_text().splitlines())
        return
    for l in (store / "prompts-closed.jsonl").read_text().splitlines():
        r = json.loads(l); _, k, kind = r["id"].split("|")
        if (batch == "ab" and kind == "ab") or (kind == "num" and batch == f"num-{k}"):
            yield r


def schema_of(rid):
    return ("two_choice", AB_SCHEMA) if rid.endswith("|ab") else ("yield", NUM_SCHEMA)


def body(model, r):
    prov, cfg, mt, *_ = CLOSED[model]
    name, sch = schema_of(r["id"])
    if prov == "anthropic":
        oc = dict(cfg.get("output_config", {})); oc["format"] = {"type": "json_schema", "schema": sch}
        return {"model": model, "max_tokens": mt, "messages": [{"role": "user", "content": r["prompt"]}], **{k: v for k, v in cfg.items() if k != "output_config"}, "output_config": oc}
    return {"model": model, "input": r["prompt"], "max_output_tokens": mt, **cfg, "text": {"format": {"type": "json_schema", "name": name, "schema": sch, "strict": True}}}


def request_hash(model, rows):
    h = hashlib.sha256(json.dumps([model, CLOSED[model][1], CLOSED[model][2]], sort_keys=True).encode())
    for r in rows:
        h.update(json.dumps(body(model, r), sort_keys=True, ensure_ascii=False).encode())
    return h.hexdigest()


def bound(model, rows):
    """Upper bound of a batch's cost: input as UTF-8 bytes of the request body + 100 per request, output as the limit times the count."""
    _, _, mt, pin, pout, _ = CLOSED[model]
    tin = sum(len(json.dumps(body(model, r), ensure_ascii=False).encode()) + 100 for r in rows)
    return {"n": len(rows), "input_tokens_bound": tin, "output_tokens_bound": mt * len(rows), "price_in_out": [pin, pout],
            "max_usd": math.ceil((tin * pin + mt * len(rows) * pout) / 1e4) / 100}


def sending_store(store):
    """Reservations, sends, fetches and resends use one ledger: the canonical store. A copy elsewhere may be scored but never sends."""
    if Path(store).resolve() != CANON.resolve():
        raise SystemExit(f"sending commands run only on {CANON}")
    return Path(store)


def check_fixed(store):
    man = json.loads(MANIFEST.read_text())
    store = Path(store)
    for name, key in (("prompts-closed.jsonl", "prompts_closed_sha256"), ("prompts-open.jsonl", "prompts_open_sha256"), ("truth.json", "truth_sha256"), ("daily4.json", "daily4_sha256")):
        if sha(store / name) != man[key]:
            raise SystemExit(f"{name} differs from the committed manifest; nothing is sent or scored")
    return man


def plan(store, model):
    for b in BATCHES:
        print(model, b, json.dumps(bound(model, list(requests_of(store, model, b)))))


def reserve(store, model, batch):
    store = sending_store(store); check_fixed(store)
    rows = list(requests_of(store, model, batch))
    out = {"model": model, "batch": batch, "request_hash": request_hash(model, rows), **bound(model, rows)}
    write_atomic(store / f"reserve-{model}-{batch}.json", json.dumps(out)); print(json.dumps(out))


def _ledger(store):
    f = Path(store) / "batches.json"
    return f, (json.loads(f.read_text()) if f.exists() else {})


class locked:
    def __init__(self, store):
        self.path = Path(store) / "batches.lock"

    def __enter__(self):
        self.fh = open(self.path, "w"); fcntl.flock(self.fh, fcntl.LOCK_EX | fcntl.LOCK_NB); return self

    def __exit__(self, *a):
        fcntl.flock(self.fh, fcntl.LOCK_UN); self.fh.close()


def spent_bound(store, prov):
    """Sum over recorded batches of this provider. A batch counts at its saved usage only when it is final and every request
    carries usage; otherwise its reserved bound (or the saved usage, if larger) is kept. Unsettled cost is never treated as zero."""
    store = Path(store); _, Bk = _ledger(store); tot = 0.0
    for key, v in Bk.items():
        model, batch = key.split(":")
        if CLOSED[model][0] != prov:
            continue
        res = json.loads((store / f"reserve-{model}-{batch}.json").read_text())["max_usd"]
        u = usage_of(store, model, batch)
        settled = bool(u) and "final_status" in v and u["billed"] == v["n"]
        tot += u["usd"] if settled else max(res, u["usd"] if u else 0.0)
    return tot


def submit(store, model, batch):
    """Create one Batch. The attempt is recorded before the provider is called; an interrupted attempt is reconciled, never resent blindly."""
    store = sending_store(store); prov = CLOSED[model][0]; man = check_fixed(store)
    with locked(store):
        f, Bk = _ledger(store); key = f"{model}:{batch}"
        if key in Bk:
            raise SystemExit(f"{key} is already recorded ({Bk[key].get('state')})")
        open_ = [k for k, v in Bk.items() if v["provider"] == prov and "final_status" not in v]
        if open_:
            raise SystemExit(f"{prov}: one batch at a time; {open_} is not yet fetched to a final state (or its outcome is unknown), nothing is sent")
        if man.get("closed_send_approved", {}).get(prov) is not True:
            raise SystemExit(f"{prov}: the committed manifest does not approve sending (the cost bound exceeds the approved limit); nothing is sent")
        rows = list(requests_of(store, model, batch))
        if batch.startswith("retry"):
            latest = closed_answers(store, model, with_status=True)
            if any(latest.get(r["id"], ("", None))[0] != "invalid_format" for r in rows):
                raise SystemExit("a request in this resend batch is no longer format-invalid; rebuild is not allowed, nothing is sent")
        rf = store / f"reserve-{model}-{batch}.json"
        if not rows or not rf.exists() or json.loads(rf.read_text())["request_hash"] != request_hash(model, rows):
            raise SystemExit("no reservation bound to these exact requests; run reserve and record it on the cost issue first")
        need = spent_bound(store, prov) + json.loads(rf.read_text())["max_usd"]
        if need > CAP_USD[prov]:
            raise SystemExit(f"{prov}: settled cost plus open bounds plus this batch = {need:.2f} USD exceeds the approved limit {CAP_USD[prov]}; nothing is sent")
        ids = {f"r{i:05d}": r["id"] for i, r in enumerate(rows)}
        write_atomic(store / f"ids-{model}-{batch}.json", json.dumps(ids))
        Bk[key] = {"state": "attempting", "provider": prov, "n": len(rows), "request_hash": request_hash(model, rows),
                   "prompts_sha256": man["prompts_closed_sha256"], "attempt_utc": datetime.datetime.now(datetime.timezone.utc).isoformat()}
        write_atomic(f, json.dumps(Bk, indent=1))
        if prov == "anthropic":
            import anthropic
            b = anthropic.Anthropic().messages.batches.create(requests=[{"custom_id": c, "params": body(model, r)} for c, r in zip(ids, rows)]); rec = {"batch": b.id}
        else:
            from openai import OpenAI
            c = OpenAI(); fn = store / f"upload-{model}-{batch}.jsonl"
            fn.write_text("".join(json.dumps({"custom_id": cid, "method": "POST", "url": "/v1/responses", "body": body(model, r)}) + "\n" for cid, r in zip(ids, rows)))
            fo = c.files.create(file=open(fn, "rb"), purpose="batch")
            b = c.batches.create(input_file_id=fo.id, endpoint="/v1/responses", completion_window="24h"); rec = {"batch": b.id, "file": fo.id}
        Bk[key].update(rec, state="submitted", submitted_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
        write_atomic(f, json.dumps(Bk, indent=1)); print(key, b.id, len(rows))


def reconcile(store, model, batch, batch_id):
    """Resolve an interrupted attempt. With a Batch id: bind it. With 'none': the provider is asked for the batches it created since
    the attempt; the entry (and its reservation) is released only if it lists none, and that evidence is saved. Otherwise the entry stays."""
    store = sending_store(store)
    with locked(store):
        f, Bk = _ledger(store); key = f"{model}:{batch}"; v = Bk.get(key, {})
        if v.get("state") != "attempting":
            raise SystemExit(f"{key} is not an interrupted attempt")
        if batch_id != "none":
            v.update(batch=batch_id, state="submitted", submitted_utc=v["attempt_utc"], reconciled=True)
            write_atomic(f, json.dumps(Bk, indent=1)); print(key, "reconciled", batch_id); return
        t0 = datetime.datetime.fromisoformat(v["attempt_utc"]) - datetime.timedelta(minutes=2); c = _client(v["provider"])
        if v["provider"] == "anthropic":
            seen = [(b.id, b.created_at) for b in c.messages.batches.list(limit=100)]
        else:
            seen = [(b.id, datetime.datetime.fromtimestamp(b.created_at, datetime.timezone.utc)) for b in c.batches.list(limit=100)]
        known = {x.get("batch") for x in Bk.values()}
        since = [i for i, t in seen if t >= t0 and i not in known]
        if since:
            raise SystemExit(f"the provider lists batches created since the attempt that the ledger does not know: {since}; bind the right id instead of 'none'")
        ev = {"key": key, "entry": v, "checked_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "provider_batches_listed": len(seen), "created_since_attempt": 0}
        with open(store / "reconcile-evidence.jsonl", "a") as fh:
            fh.write(json.dumps(ev, default=str) + "\n")
        del Bk[key]
        write_atomic(f, json.dumps(Bk, indent=1)); print(key, "released after the provider listed no batch since the attempt")


def _client(prov):
    if prov == "anthropic":
        import anthropic
        return anthropic.Anthropic()
    from openai import OpenAI
    return OpenAI()


def parse_raw(prov, r):
    """(obtained, text, served model, finish) of one raw batch result line"""
    if prov == "anthropic":
        res = r["result"]
        if res["type"] != "succeeded":
            return False, None, None, res["type"]
        m = res["message"]
        return True, "".join(x.get("text", "") for x in m["content"] if x["type"] == "text") or None, m.get("model"), m.get("stop_reason")
    resp = r.get("response") or {}; bd = resp.get("body") or {}
    if r.get("error") or resp.get("status_code") != 200 or not bd or bd.get("error"):
        return False, None, None, "error"
    parts = [p for o in bd.get("output", []) if o.get("type") == "message" for p in o.get("content", [])]
    if any(p.get("type") == "refusal" for p in parts):
        return True, None, bd.get("model"), "refusal"
    t = "".join(p.get("text", "") for p in parts if p.get("type") == "output_text")
    return True, t or None, bd.get("model"), bd.get("status")


def validate(rid, text, finish):
    """Format check only: never looks at a reference yield, a date or a plausible range. Returns (status, value)."""
    if finish == "refusal":
        return "refusal", None
    if finish in ("max_tokens", "incomplete") or not text:
        return "invalid_format", None
    try:
        o = json.loads(text)
    except ValueError:
        return "invalid_format", None
    if rid.endswith("|ab"):
        ok = isinstance(o, dict) and set(o) == {"answer"} and o["answer"] in ("higher", "lower")
        return ("valid", o["answer"]) if ok else ("invalid_format", None)
    v = o.get("yield_percent") if isinstance(o, dict) and set(o) == {"yield_percent"} else None
    ok = isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
    return ("valid", float(v)) if ok else ("invalid_format", None)


def fetch(store):
    store = sending_store(store); clients = {}
    with locked(store):
        f, Bk = _ledger(store)
        for key, v in Bk.items():
            if v.get("state") != "submitted" or "final_status" in v:
                continue
            model, batch = key.split(":"); prov = v["provider"]; rawf = store / f"raw-{model}-{batch}.jsonl"
            now = datetime.datetime.now(datetime.timezone.utc); age = (now - datetime.datetime.fromisoformat(v["submitted_utc"])).total_seconds() / 60
            if rawf.exists():
                raw = [json.loads(l) for l in rawf.read_text().splitlines() if l.strip()]; status = v.get("raw_status", "recovered")
            else:
                c = clients.setdefault(prov, _client(prov))
                if prov == "anthropic":
                    b = c.messages.batches.retrieve(v["batch"]); status = b.processing_status; print(key, status, b.request_counts, f"{age:.0f} min")
                    if status != "ended":
                        continue
                    raw = [{"custom_id": r.custom_id, "result": r.result.to_dict()} for r in c.messages.batches.results(v["batch"])]
                else:
                    b = c.batches.retrieve(v["batch"]); status = b.status; print(key, status, b.request_counts, f"{age:.0f} min")
                    if status not in ("completed", "failed", "expired", "cancelled"):
                        continue
                    txt = (c.files.content(b.output_file_id).text if b.output_file_id else "") + (c.files.content(b.error_file_id).text if b.error_file_id else "")
                    raw = [json.loads(l) for l in txt.splitlines() if l.strip()]
                v["raw_status"] = status; v["raw_saved_utc"] = now.isoformat()
                write_atomic(rawf, "".join(json.dumps(r) + "\n" for r in raw)); write_atomic(f, json.dumps(Bk, indent=1))
            ids = json.loads((store / f"ids-{model}-{batch}.json").read_text()); got = {}
            for r in raw:
                if r["custom_id"] not in ids or r["custom_id"] in got:
                    raise SystemExit("unknown or duplicate custom_id in a batch result")
                ok, t, rm, fin = parse_raw(prov, r)
                st, val = validate(ids[r["custom_id"]], t, fin) if ok else ("not_obtained", None)
                got[r["custom_id"]] = {"id": ids[r["custom_id"]], "status": st, "value": val, "model": rm, "finish": fin, "batch": batch}
            rows = [got.get(cid, {"id": i, "status": "absent", "value": None, "model": None, "finish": None, "batch": batch}) for cid, i in ids.items()]
            write_atomic(store / f"answers-closed-{model}-{batch}.jsonl", "".join(json.dumps(r) + "\n" for r in rows))
            v.update(final_status=status, fetched_utc=v.get("raw_saved_utc", now.isoformat()), valid=sum(r["status"] == "valid" for r in rows))
            write_atomic(f, json.dumps(Bk, indent=1)); print(key, "saved", v["valid"], "valid of", len(rows))
        print("open", [k for k, v in Bk.items() if "final_status" not in v])


def cancel(store, model, batch):
    store = sending_store(store)
    with locked(store):
        f, Bk = _ledger(store); v = Bk[f"{model}:{batch}"]; c = _client(v["provider"])
        (c.messages.batches.cancel if v["provider"] == "anthropic" else c.batches.cancel)(v["batch"])
        v["cancel_requested_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat(); write_atomic(f, json.dumps(Bk, indent=1)); print("cancel requested", model, batch)


def usage_of(store, model, batch):
    rawf = Path(store) / f"raw-{model}-{batch}.jsonl"
    if not rawf.exists():
        return None
    _, _, _, pin, pout, _ = CLOSED[model]; tin = tout = n = 0
    for l in rawf.read_text().splitlines():
        r = json.loads(l)
        u = (r["result"].get("message") or {}).get("usage") if "result" in r else ((r.get("response") or {}).get("body") or {}).get("usage")
        if u:
            tin += u["input_tokens"]; tout += u["output_tokens"]; n += 1
    return {"billed": n, "input_tokens": tin, "output_tokens": tout, "usd": (tin * pin + tout * pout) / 1e6}


def usage(store):
    _, Bk = _ledger(store); tot = {}
    for key, v in Bk.items():
        model, batch = key.split(":"); u = usage_of(store, model, batch)
        print(key, u or "not fetched", v.get("final_status"))
        if u:
            tot[v["provider"]] = tot.get(v["provider"], 0) + u["usd"]
    print({k: round(x, 2) for k, x in tot.items()})


def retry(store, model, rnd):
    """Requests whose latest answer is format-invalid, with the fixed repair sentence appended. Refusals and provider errors are not resent."""
    store = sending_store(store); rnd = int(rnd)
    if rnd not in (1, 2):
        raise SystemExit("at most two resends")
    _, Bk = _ledger(store)
    prev = list(BATCHES) if rnd == 1 else ["retry1"]
    if any("final_status" not in Bk.get(f"{model}:{b}", {}) for b in prev):
        raise SystemExit("the previous round is not completely fetched; a resend round is built only from its final results")
    latest = closed_answers(store, model, with_status=True)
    prompts = {json.loads(l)["id"]: json.loads(l)["prompt"] for l in (store / "prompts-closed.jsonl").read_text().splitlines()}
    rows = [{"id": i, "prompt": prompts[i] + "\n\n" + REPAIR} for i, (st, _) in latest.items() if st == "invalid_format"]
    name = f"retry{rnd}"
    if (store / f"requests-{model}-{name}.jsonl").exists():
        raise SystemExit("this retry round is already built")
    write_atomic(store / f"requests-{model}-{name}.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(model, name, len(rows), json.dumps(bound(model, rows)) if rows else "")


def closed_answers(store, model, with_status=False):
    """id -> value from the first valid answer across the first round and the resend rounds"""
    out = {}
    names = list(BATCHES) + ["retry1", "retry2"]
    for b in names:
        f = Path(store) / f"answers-closed-{model}-{b}.jsonl"
        if not f.exists():
            continue
        for l in f.read_text().splitlines():
            r = json.loads(l)
            if out.get(r["id"], ("", None))[0] != "valid":
                out[r["id"]] = (r["status"], r["value"])
    return out if with_status else {i: v for i, (st, v) in out.items() if st == "valid"}


# ---------------------------------------------------------------- scoring

ONLY = re.compile(r"\**\s*(-?\d+(?:\.\d+)?)\s*%?\s*\**")


def open_answers(store, tag):
    """numeric answers: the whole text must be one number; two-choice: the whole text must be higher or lower"""
    out, stats = {}, {"n": 0, "not_numeric_only": 0, "not_one_word": 0, "finish_not_stop": 0}
    f = Path(store) / f"answers-open-{tag}.jsonl"
    if not f.exists():
        return None, stats
    want = {json.loads(l)["id"] for l in (Path(store) / "prompts-open.jsonl").read_text().splitlines()}
    lines = f.read_text().splitlines()
    if {json.loads(l)["id"] for l in lines} != want or len(lines) != len(want):
        raise SystemExit(f"{f.name}: ids differ from the fixed prompts")
    runf = Path(store) / f"run-open-{tag}.json"
    run = json.loads(runf.read_text()) if runf.exists() else {}
    stats["run_prompts_sha256_matches"] = (run.get("prompts_sha256") == sha(Path(store) / "prompts-open.jsonl")) if run else None
    stats["run_revision_matches"] = (run.get("revision") == OPEN[tag][1]) if run else None
    stats["answers_sha256"] = sha(f)
    for l in lines:
        r = json.loads(l); t = r.get("text") or ""
        if "assistantfinal" in t:
            t = t.rsplit("assistantfinal", 1)[1]
        t = unicodedata.normalize("NFKC", t).strip(); stats["n"] += 1; stats["finish_not_stop"] += r.get("finish") != "stop"
        if r["id"].endswith("|ab"):
            w = t.lower().strip(" .!\"'*")
            if w in ("higher", "lower"):
                out[r["id"]] = w
            else:
                stats["not_one_word"] += 1
        else:
            m = ONLY.fullmatch(t)
            if m:
                out[r["id"]] = float(m.group(1))
            else:
                stats["not_numeric_only"] += 1
    return out, stats


def boundary_class(dates, bnd):
    return "pre" if dates[-1] <= bnd[0] else "post" if dates[0] > bnd[1] else "straddle"


def two_choice(D, T, ans, k, rng):
    """balanced accuracy of the two-choice answers and of the sign of numeric differences, on common valid pairs, block bootstrap"""
    import numpy as np
    per_block = []
    for i in T["ab_block_starts"]:
        ds = D.days[i:i + L]; rows = []
        for h, m in ((1, 20), (5, 16)):
            for j in range(m):
                dt = D.y[k][i + j + h] - D.y[k][i + j]
                if dt == 0:
                    continue
                ab = ans.get(f"{ds[j]}>{ds[j + h]}|{k}|ab"); a0, a1 = ans.get(f"{ds[j]}|{k}|num"), ans.get(f"{ds[j + h]}|{k}|num")
                if ab is None:
                    continue
                up = dt > 0
                num_valid = a0 is not None and a1 is not None
                num_ok = num_valid and a1 != a0 and ((a1 > a0) == up)   # a missing numeric answer or a zero difference counts as wrong
                rows.append((h, up, (ab == "higher") == up, bool(num_ok), bool(num_valid)))
        per_block.append(rows)

    def bal(blocks, col, h=None, both=False):
        r = [x for b in blocks for x in b if (h is None or x[0] == h) and (x[4] or not both)]
        ups = [x[col] for x in r if x[1]]; dn = [x[col] for x in r if not x[1]]
        return (np.mean(ups) + np.mean(dn)) / 2 if ups and dn else np.nan

    out = {"n_pairs_two_choice_valid": sum(len(b) for b in per_block), "n_pairs_both_valid": sum(x[4] for b in per_block for x in b)}
    idx = rng.integers(0, len(per_block), size=(B, len(per_block)))
    for name, h in (("all", None), ("h1", 1), ("h5", 5)):
        e = {}
        for nm, fn in (("two_choice", lambda bl: bal(bl, 2, h)), ("numeric_sign", lambda bl: bal(bl, 3, h)), ("difference_on_pairs_valid_in_both", lambda bl: bal(bl, 2, h, True) - bal(bl, 3, h, True))):
            bs = np.array([fn([per_block[j] for j in ii]) for ii in idx])
            e[nm] = {"point": float(fn(per_block)), "ci": [pct(bs), pct(bs, 97.5)]}
        out[name] = e
    return out


def score(store, outp):
    import numpy as np
    store = Path(store); D = Data(store); T = json.loads((store / "truth.json").read_text()); man = check_fixed(store)
    rng = np.random.default_rng(SEED + 2)
    blocks = T["blocks"]
    pre = [b for b in blocks if b["period"] == "pre"]; rec = [b for b in blocks if b["period"] == "recent"]
    idx = lambda bl: np.array([b["start"] for b in bl])[:, None] + np.arange(L)[None, :] if bl else None
    res = {"spec": man["spec"], "manifest_sha256": sha(MANIFEST), "code_sha256": sha(__file__), "truth_sha256": sha(store / "truth.json"),
           "daily4_sha256": sha(store / "daily4.json"), "prompts_open_sha256": sha(store / "prompts-open.jsonl"), "prompts_closed_sha256": sha(store / "prompts-closed.jsonl"),
           "bootstrap_reps": B, "seed": SEED + 2, "models": {}}
    models = [(t, "open") for t in OPEN] + [(m, "closed") for m in CLOSED]
    for name, kind in models:
        if kind == "open":
            ans, stats = open_answers(store, name)
        else:
            ans = closed_answers(store, name); stats = {"n_valid": len(ans)} if ans else {}
            ans = ans or None
        if not ans:
            continue
        m = {"kind": kind, "role": "main", "answers": stats, "series": {}, "two_choice": {}}
        if kind == "closed":
            bnd = CLOSED[name][5]
            grp = {g: [b for b in rec if boundary_class(b["dates"], bnd) == g] for g in ("pre", "straddle", "post")}
            m["recent_blocks"] = {g: len(v) for g, v in grp.items()}; post_blocks = grp["post"]
            served = set()
            for b in list(BATCHES) + ["retry1", "retry2"]:
                f = store / f"answers-closed-{name}-{b}.jsonl"
                if f.exists():
                    served |= {json.loads(l)["model"] for l in f.read_text().splitlines()}
            m["served_models"] = sorted(x for x in served if x)
        else:
            post_blocks = rec
        A = lambda bl, k: np.array([[ans.get(f"{d}|{k}|num", np.nan) for d in b["dates"]] for b in bl], float) if bl else None
        keep = {}
        for k in SERIES:
            c = cell(D, k, idx(pre), A(pre, k), idx(post_blocks), A(post_blocks, k), rng)
            a = A(pre, k); y = D.y[k][idx(pre)]
            c["mae_bp_median"] = float(np.nanmedian(np.abs(a - y)) * 100)
            dec = [len(str(v).split(".")[1]) if "." in str(v) else 0 for v in a[~np.isnan(a)].tolist()]
            c["answer_decimals"] = {str(d): dec.count(d) for d in sorted(set(dec))}
            for sh in (-1, 1):
                x = control(D, k, idx(pre), a, "fast", rng, sh)
                c[f"fast_coef_truth_shift_{sh:+d}"] = x
            sub = [0, 5, 10, 15, 20]
            ra, rt = a[:, sub], y[:, sub]; okc = ~np.isnan(ra).any(1)
            if okc.sum() > 10:
                o = np.array([-10, -5, 0, 5, 10.0]); P = np.eye(5) - np.vstack([np.ones(5), o]).T @ np.linalg.pinv(np.vstack([np.ones(5), o]).T)
                ea, et = ra[okc] @ P, rt[okc] @ P
                c["rho_cd_5point"] = float((ea * et).sum() / math.sqrt((ea * ea).sum() * (et * et).sum())) if (ea * ea).sum() > 1e-12 else None
            if kind == "closed":
                for g in ("pre", "straddle"):
                    if len(grp[g]) >= 2:
                        c[f"recent_{g}_coef"] = {bd: control(D, k, idx(grp[g]), A(grp[g], k), bd, rng) for bd in BANDS}
            keep[k] = (c.pop("_valid", None), c.pop("_boot", None), c.pop("_W", None))
            m["series"][k] = c
        diffs = {}
        ks = [k for k in SERIES if keep[k][0] is not None]
        for i, k1 in enumerate(ks):
            for k2 in ks[i + 1:]:
                both = keep[k1][0] & keep[k2][0]   # blocks valid for both series; point and interval use exactly these blocks
                if both.sum() < 30:
                    diffs[f"{k1}-{k2}"] = {"n_common_blocks": int(both.sum()), "undecidable": True}
                    continue
                Ic = idx(pre)[both]; W = boot_weights(rng, int(both.sum()))
                p1, b1 = fit(A(pre, k1)[both], D.X[k1][Ic], W); p2, b2 = fit(A(pre, k2)[both], D.X[k2][Ic], W)
                diffs[f"{k1}-{k2}"] = {"n_common_blocks": int(both.sum())} | {bd: {"point": float(p1[j] - p2[j]), "ci": [pct(b1[:, j] - b2[:, j]), pct(b1[:, j] - b2[:, j], 97.5)]}
                                                                              for j, bd in enumerate(BANDS)}
        m["country_differences"] = diffs
        for k in AB_SERIES:
            m["two_choice"][k] = two_choice(D, T, ans, k, rng)
        res["models"][name] = m
        print(name, {k: (v["display"]["label"], v["display"]["flags"]) for k, v in m["series"].items()}, flush=True)
    write_atomic(outp, json.dumps(res, indent=1))


if __name__ == "__main__":
    cmd, *a = sys.argv[1:]
    {"extract": extract, "sample": sample, "design": design, "plan": plan, "reserve": reserve, "submit": submit, "reconcile": reconcile,
     "fetch": fetch, "cancel": cancel, "usage": usage, "retry": retry, "score": score}[cmd](*a)
