"""Memory: offline post-hoc sensitivity analyses extended to gpt-5.5-2026-04-23 (run 2026-12-06).

Run after every primary result had been seen. No primary rule or saved result is changed; nothing is sent and the answer
store is read only. The estimators are those of the existing scripts, imported and called unchanged:

A  simultaneous max-statistic 95% bands as in critical_review.run (inference block): eight models, 32 cells x 4 coefficients
   (128), and on the same weights the seven-model family (first 28 cells, 112); four resampling schemes, 5000 each, seed 20261206
B  gpt-5.5 subperiod (2011-2016, 2017-2022) and trimmed (six highest-variance blocks per country excluded) profiles,
   the rule of encompassing_rcrt.cmd_robustness section 6
C  gpt-5.5 German WT1010 on-the-run reference, the rule of cmd_robustness section 1 (local CSV cache only; skipped if missing)
D  gpt-5.5 weekly-basis ablation and rho/kappa decomposition: revision_analyses.analysis_real, with the primary bootstrap weights
   captured by replaying cmd_score for gpt-5.5 alone as encompassing_gpt55.score did
E  gpt-5.5 MedAE / daily-change correlation / slopes per series (the "real" rows of analysis_coarse; daily_change.py)

WSL, from the repository root:
  uv run --frozen --extra pilot python papers/memory/experiments/gpt55_sensitivity.py --output papers/memory/results/gpt55-sensitivity-20261206.json
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import subprocess
import time
from pathlib import Path

import numpy as np

import critical_review as review
import daily_change as dch
import revision_analyses as rev

enc = review.enc
HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
MODEL = "gpt-5.5-2026-04-23"
MAIN = "encompassing-main-20261114.json"
G55 = "encompassing-gpt55-20261123.json"
ROB = "encompassing-robustness-20261114.json"
SEED = 20261206
REPS = 5000
ROBUST_SEED = 20261160  # cmd_robustness seed; a fresh generator is started for B and again for C
SCHEMES = (("iid", 1), ("moving3", 3), ("moving6", 6), ("year", 1))
NOTE = ("Post-hoc sensitivity analysis run on 2026-12-06 after all primary results (seven-model and gpt-5.5) and the earlier "
        "sensitivity analyses had been seen. No primary rule, threshold or saved result is changed; existing result files are "
        "read only. B and C: cmd_robustness advanced one generator (seed 20261160) sequentially across models and sections; "
        "here a fresh default_rng(20261160) is started for B and another for C, so gpt-5.5 intervals use draws equivalent to "
        "being the first model of each section, not a continuation of the saved stream. A uses its own generator (seed 20261206) "
        "and is not a replay of critical-review-20261115-checked.json; the 112-coefficient band is recomputed on the same draws.")


def strict(x):
    """numpy -> JSON types without hiding non-finite values (json.dumps(allow_nan=False) then rejects them)."""
    if isinstance(x, dict):
        return {k: strict(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [strict(v) for v in x]
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return float(x)
    if isinstance(x, np.ndarray):
        return strict(x.tolist())
    return x


def matrix(answers, blocks, country):
    return np.array([[answers.get(f"{day}|{country}|num", np.nan) for day in b["dates"]] for b in blocks], float)


def answers_of(model, kind):
    return enc.frozen.open_answers(enc.CANON, model)[0] if kind == "open" else enc.frozen.closed_answers(enc.CANON, model)


def interval(b):
    return [enc.clean_float(enc.pct(b, 2.5)), enc.clean_float(enc.pct(b, 97.5))]


# ---------------------------------------------------------------- B: section 6 of cmd_robustness, one cell

def subperiod_trimmed(days, y, pre, ipre, A_full, rng):
    bvar = np.var(y[ipre], axis=1)
    drop_n = max(1, int(round(0.10 * len(pre))))
    subsets = {
        "2011-2016": np.array([i for i, b in enumerate(pre) if 2011 <= int(b["dates"][10][:4]) <= 2016]),
        "2017-2022": np.array([i for i, b in enumerate(pre) if 2017 <= int(b["dates"][10][:4]) <= 2022]),
        "trim_top10pct_var": np.sort(np.argsort(bvar)[:-drop_n]),
    }
    out = {}
    for sname, s_idx in subsets.items():
        Is, As = ipre[s_idx], A_full[s_idx]
        ks = (np.isfinite(As) & np.isfinite(y[Is])).sum(1) >= 18
        Ik, Ak = Is[ks], As[ks]
        dk = [[days[idx] for idx in row] for row in Ik]
        Wk = enc.boot_weights(rng, len(Ak), enc.B_MAIN)
        pt_s, bt_s, _, _ = enc.fit_encompassing_single(y[Ik], Ik, dk, Ak, Wk)
        gate_s, _ = enc.gate_from_boot(bt_s) if ks.sum() >= 30 else ("undecidable", None)
        out[sname] = {"n_blocks": int(len(s_idx)), "n_valid_blocks": int(ks.sum()), "gate_if_ge30": gate_s,
                      "tiers": {t: {"point": enc.clean_float(pt_s[t]), "ci": interval(bt_s[t])} for t in enc.TIERS}}
    out["trim_top10pct_var"]["dropped_block_positions"] = sorted(int(i) for i in np.argsort(bvar)[-drop_n:])
    return out


def run(reps=REPS):
    t0 = time.monotonic()
    timing = {}
    enc.frozen.check_fixed(enc.CANON)
    d = json.loads((enc.CANON / "daily4.json").read_text())
    truth = json.loads((enc.CANON / "truth.json").read_text())
    days = d["days"]
    pre = [b for b in truth["blocks"] if b["period"] == "pre"]
    rec = [b for b in truth["blocks"] if b["period"] == "recent"]
    ipre = np.array([b["start"] for b in pre])[:, None] + np.arange(enc.L)
    assert len(pre) == 60 and np.all(np.diff(ipre[:, 0]) >= enc.L), "moving blocks require chronological, disjoint blocks"
    y_map = {k: np.asarray(d[k], float) for k in enc.SERIES}
    archives = {n: json.loads((RESULTS / n).read_text()) for n in (MAIN, G55, ROB)}
    main, g55, rob = archives[MAIN]["models"], archives[G55]["models"], archives[ROB]
    assert list(g55) == [MODEL] and len(main) == 7 and MODEL not in main
    models = [(m, r["kind"], r) for m, r in main.items()] + [(MODEL, g55[MODEL]["kind"], g55[MODEL])]
    assert models[-1][1] == "closed"

    # answer matrices and the point check of every cell before any use (atol 1e-8 against the saved results)
    answers, mats, stats, keys, hashes = {}, {}, [], [], {}
    for model, kind, record in models:
        answers[model] = answers_of(model, kind)
        for k in enc.SERIES:
            A = matrix(answers[model], pre, k)
            key = f"{model}|{k}"
            mats[key] = A
            hashes[key] = hashlib.sha256(A.tobytes()).hexdigest()
            s = review.sufficient(y_map[k], ipre, days, A)
            p, _ = review.fit_stats(s, np.ones((1, len(pre))))
            saved = record["series"][k]["tiers"]
            np.testing.assert_allclose(p, [saved[t]["point"] for t in enc.TIERS], atol=1e-8, rtol=0, err_msg=key)
            assert int(s[0].sum()) == record["series"][k]["n_valid_blocks"], key
            stats.append(s)
            keys.append(key)
    assert len(keys) == 32 and keys[28:] == [f"{MODEL}|{k}" for k in enc.SERIES]
    post55 = [b for b in rec if enc.frozen.boundary_class(b["dates"], enc.frozen.CLOSED[MODEL][5]) == "post"]
    assert len(post55) == g55[MODEL]["recent_blocks"]["post"]
    out = {"post_hoc": True, "run_date": "2026-12-06", "note": NOTE, "model": MODEL, "seed": SEED, "resamples": reps,
           "robustness_seed_fresh": ROBUST_SEED, "numpy": np.__version__, "blocks": len(pre),
           "input_sha256": {n: enc.sha(enc.CANON / n) for n in ("daily4.json", "truth.json")},
           "aggregate_sha256": {n: enc.sha(RESULTS / n) for n in (MAIN, G55, ROB)},
           "answer_matrix_sha256": hashes,
           "code_sha256": {p.name: enc.sha(p) for p in map(Path, (
               __file__, review.__file__, enc.__file__, enc.frozen.__file__, rev.__file__, dch.__file__))},
           "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, cwd=HERE).strip(),
           "experiments_dirty": bool(subprocess.check_output(["git", "status", "--porcelain", "--", "."], text=True, cwd=HERE).strip()),
           "points_checked_against_saved": {"cells": 32, "atol": 1e-8, "files": [MAIN, G55]}}

    # ---------------------------------------------------------------- A
    s0 = time.monotonic()
    rng = np.random.default_rng(SEED)
    years = [b["dates"][0][:4] for b in pre]
    part_a = {"families": {"128": "8 models x 4 series x [level, Y, M, W]", "112": "first 28 cells (seven models), same draws"},
              "scheme_order": [s for s, _ in SCHEMES], "schemes": {}}
    for scheme, span in SCHEMES:
        W = review.weights(rng, len(pre), reps, span, years if scheme == "year" else None)
        fits = [review.fit_stats(s, W) for s in stats]
        points = np.concatenate([p for p, _ in fits])
        draws = np.concatenate([b for _, b in fits], axis=1)
        q128, lo128, hi128 = review.simultaneous(points, draws)
        q112, lo112, hi112 = review.simultaneous(points[:112], draws[:, :112])
        cells = {}
        for ci, key in enumerate(keys):
            p, b = fits[ci]
            model, k = key.split("|")
            saved = (g55 if model == MODEL else main)[model]["series"][k]["tiers"]
            assert np.allclose(p, [saved[t]["point"] for t in enc.TIERS], atol=1e-8, rtol=0), key
            lb, _ = enc.gate_from_boot({t: b[:, j] for j, t in enumerate(enc.TIERS)})
            sl = slice(ci * 4, ci * 4 + 4)
            cell = {"marginal_label": lb, "all_four_lower_positive_128": bool(np.all(lo128[sl] > 0)), "tiers": {}}
            if ci < 28:
                cell["all_four_lower_positive_112"] = bool(np.all(lo112[sl] > 0))
            for j, t in enumerate(enc.TIERS):
                entry = {"point": float(p[j]), "marginal_ci": np.quantile(b[:, j], [.025, .975]).tolist(),
                         "simultaneous_ci_128": [float(lo128[ci * 4 + j]), float(hi128[ci * 4 + j])]}
                if ci < 28:
                    entry["simultaneous_ci_112"] = [float(lo112[ci * 4 + j]), float(hi112[ci * 4 + j])]
                cell["tiers"][t] = entry
            cells[key] = cell
        part_a["schemes"][scheme] = {
            "max_statistic_95_128": q128, "max_statistic_95_112": q112,
            "cells_all_four_lower_positive_128": [k for k, c in cells.items() if c["all_four_lower_positive_128"]],
            "cells_all_four_lower_positive_112": [k for k, c in cells.items() if c.get("all_four_lower_positive_112")],
            "cells": cells}
        print(f"A {scheme}: q128={q128:.3f} q112={q112:.3f} elapsed={time.monotonic() - t0:.1f}s", flush=True)
    out["A_simultaneous_bands"] = part_a
    timing["A"] = time.monotonic() - s0

    # ---------------------------------------------------------------- B
    s0 = time.monotonic()
    check = np.random.default_rng(0)  # implementation check only: points do not depend on the draws
    saved_rob = rob["subperiod_and_trimmed_profiles"]
    for model, _, _ in models[:-1]:
        for k in enc.SERIES:
            mine = subperiod_trimmed(days, y_map[k], pre, ipre, mats[f"{model}|{k}"], check)
            for sname in ("2011-2016", "2017-2022", "trim_top10pct_var"):
                a, b = mine[sname], saved_rob[model][k][sname]
                assert a["n_valid_blocks"] == b["n_valid_blocks"], (model, k, sname)
                for t in enc.TIERS:
                    assert abs(a["tiers"][t]["point"] - b["tiers"][t]["point"]) < 1e-8, (model, k, sname, t)
    rng_b = np.random.default_rng(ROBUST_SEED)
    out["B_subperiod_and_trimmed"] = {
        "rule": "encompassing_rcrt.cmd_robustness section 6; B_MAIN=2000 iid block bootstrap; gate only with >=30 valid blocks",
        "reimplementation_checked": "points of all 7 saved models x 4 series x 3 subsets equal the robustness file (atol 1e-8)",
        "generator": f"fresh default_rng({ROBUST_SEED}), series order {list(enc.SERIES)}, subsets in the order listed",
        "series": {k: subperiod_trimmed(days, y_map[k], pre, ipre, mats[f"{MODEL}|{k}"], rng_b) for k in enc.SERIES}}
    timing["B"] = time.monotonic() - s0
    print(f"B done elapsed={time.monotonic() - t0:.1f}s", flush=True)

    # ---------------------------------------------------------------- C
    s0 = time.monotonic()
    csv_cache = enc.BASE_STORE / "bundesbank_wt1010.csv"
    if not csv_cache.is_file():
        out["C_de_wt1010"] = {"skipped": f"local WT1010 CSV missing at {csv_cache}; not downloaded"}
    else:
        txt = csv_cache.read_text()
        sep = ";" if ";" in txt.splitlines()[0] else ","
        rows = list(csv.DictReader(txt.splitlines(), delimiter=sep))
        wt_vals = {r["TIME_PERIOD"]: float(r["OBS_VALUE"]) for r in rows if r.get("OBS_VALUE") not in (None, "", "NaN", ".")}
        y_wt = np.array([wt_vals.get(day, np.nan) for day in days], float)
        saved_wt = rob["de_wt1010_sensitivity"]["models"]
        check = np.random.default_rng(0)
        for model, kind, _ in models[:-1]:
            post_b = [b for b in rec if enc.frozen.boundary_class(b["dates"], enc.frozen.CLOSED[model][5]) == "post"] if kind == "closed" else rec
            c = enc.score_cell(days, y_wt, ipre, mats[f"{model}|DE10Y"], idx(post_b), matrix(answers[model], post_b, "DE10Y"), check)
            for t in enc.TIERS:
                assert abs(c["tiers"][t]["point"] - saved_wt[model]["tiers"][t]["point"]) < 1e-8, (model, t)
        A_post = matrix(answers[MODEL], post55, "DE10Y")
        hashes[f"{MODEL}|DE10Y|post_boundary"] = hashlib.sha256(A_post.tobytes()).hexdigest()
        c_wt = enc.score_cell(days, y_wt, ipre, mats[f"{MODEL}|DE10Y"], idx(post55), A_post, np.random.default_rng(ROBUST_SEED))
        c_wt.pop("_keep_pre", None)
        c_wt.pop("_boot", None)
        prim = g55[MODEL]["series"]["DE10Y"]
        out["C_de_wt1010"] = {
            "rule": "encompassing_rcrt.cmd_robustness section 1 (score_cell on the WT1010 reference, gpt-5.5 post-boundary blocks)",
            "wt1010_sha256": enc.sha(csv_cache),
            "wt1010_sha256_equals_robustness_file": enc.sha(csv_cache) == rob["wt1010_sha256"],
            "reimplementation_checked": "WT1010 points of all 7 saved models equal the robustness file (atol 1e-8)",
            "generator": f"fresh default_rng({ROBUST_SEED})",
            "primary_reference": {"label": prim["label"], "flags": prim["flags"], "tiers": prim["tiers"]},
            "wt1010_reference": c_wt}
    timing["C"] = time.monotonic() - s0
    print(f"C done elapsed={time.monotonic() - t0:.1f}s", flush=True)

    # ---------------------------------------------------------------- D
    s0 = time.monotonic()
    frozen = rev.enc.frozen
    saved_open, saved_closed = frozen.OPEN, frozen.CLOSED
    frozen.OPEN, frozen.CLOSED = {}, {MODEL: saved_closed[MODEL]}
    try:
        real = rev.analysis_real(d, days, ipre, archives[G55])
    finally:
        frozen.OPEN, frozen.CLOSED = saved_open, saved_closed
    assert set(real["answer_matrix_sha256"]) == {f"{MODEL}|{k}" for k in enc.SERIES}
    assert all(real["answer_matrix_sha256"][k] == hashes[k] for k in real["answer_matrix_sha256"])
    out["D_weekly_basis_and_rhokappa"] = rev.jsonable(real) | {
        "replay": "cmd_score replayed in memory for gpt-5.5 alone (OPEN={}, CLOSED={gpt-5.5}), as encompassing_gpt55.score; "
                  "W-full intervals asserted equal to encompassing-gpt55-20261123.json",
        "variants": {k: list(v) for k, v in rev.VARIANTS.items()}}
    timing["D"] = time.monotonic() - s0
    print(f"D done elapsed={time.monotonic() - t0:.1f}s", flush=True)

    # ---------------------------------------------------------------- E
    s0 = time.monotonic()
    part_e = {}
    for k in enc.SERIES:
        A, Y = mats[f"{MODEL}|{k}"], y_map[k][ipre]
        keep = (np.isfinite(A) & np.isfinite(Y)).sum(1) >= 18
        c = g55[MODEL]["series"][k]
        assert int(keep.sum()) == c["n_valid_blocks"]
        medae = float(np.nanmedian(np.abs(A[keep] - Y[keep]) * 100.0))
        assert abs(medae - c["mae_bp_median"]) < 1e-9, k
        part_e[k] = {"medae_bp": medae, "mae_bp_mean": c["mae_bp_mean"], "rho_cd_5point": c["rho_cd_5point"],
                     "daily_change_corr": dch.daily_change_corr(A[keep], Y[keep]), "valid_blocks": int(keep.sum()),
                     "valid_pairs": int(np.isfinite(np.diff(A[keep], axis=1)).sum()),
                     "points": {t: c["tiers"][t]["point"] for t in enc.TIERS}}
    out["E_errors_and_daily_change"] = {"form": "analysis_coarse 'real' rows plus daily_change.daily_change_corr", "series": part_e}
    timing["E"] = time.monotonic() - s0

    after = {n: enc.sha(enc.CANON / n) for n in ("daily4.json", "truth.json")}
    assert after == out["input_sha256"], "store changed during the computation"
    out["timing_s"] = timing
    out["elapsed_s"] = time.monotonic() - t0
    out["computed_utc"] = dt.datetime.now(dt.UTC).isoformat()
    return strict(out)


def idx(blocks):
    return np.array([b["start"] for b in blocks])[:, None] + np.arange(enc.L)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resamples", type=int, default=REPS, help="A only; the recorded run uses the default")
    args = parser.parse_args()
    payload = json.dumps(run(args.resamples), indent=1, allow_nan=False)
    with args.output.open("x") as f:
        f.write(payload + "\n")
    print(f"Saved {args.output}", flush=True)
