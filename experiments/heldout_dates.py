"""Memory: replication on unused dates (spec: heldout-dates-plan-20261116.md, approved 2026-11-16).

  prepare                draw the unused-date blocks once and write the store and the manifest (no send)
  check                  verify the store, manifest and code hashes (no send)
  plan MODEL             byte-bound cost per batch (no send)
  declare MODEL START    fix the two-hour window of one model (START = start time in the #19 reservation comment)
  record-unscored MODEL REASON   keep the acquisition record of an unacquired / incomplete model (H1, H2 = 評価不能)
  reserve MODEL          bind the per-series reservations to their exact requests (local files)
  execute MODEL          send the four series batches one at a time, poll, cancel at 90 minutes, one format-only resend
  fetch | usage          poll / settle saved batches
  cancel MODEL BATCH     request cancellation of one batch
  score MODEL            score a model whose batches are all terminal and uncancelled
  selftest OUT           run the scoring path on synthetic answers built from reference values (no send, no store write)

Method, prompts and settings are those of resolution.py / encompassing_rcrt.py, unchanged. The primary store is read-only.
API keys reach only reserve/execute/fetch/cancel through scripts/with_api_keys.py. Answer texts never enter Git.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import importlib.util
import json
import math
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = Path.home() / ".local/share/academic-research"
PRIMARY = BASE / "jgb-rate-memory-resolution-20261110"
STORE = BASE / "memory-heldout-dates-20261116"
MANIFEST = HERE / "heldout-manifest-20261116.json"
RESULT = HERE.parent / "results/heldout-dates-20261116.json"

MODELS = ("claude-opus-4-5-20251101", "gpt-5.4-mini-2026-03-17")
CAP_USD = {"anthropic": 6.0, "openai": 3.0}
SERIES_ORDER = ("JP10Y", "US10Y", "DE10Y", "FR10Y")
BATCHES = tuple(f"num-{k}" for k in SERIES_ORDER)
SEED_SAMPLE, SEED_BOOT = 20261116, 20261117
TARGET, MINIMUM, ATTEMPTS = 40, 30, 200
WINDOW = ("2011-01-01", "2024-12-31")
GAP_SPLIT = "2022-10-01"        # descriptive split: 2011-2022 gaps vs blocks from 2022-10 onward
B_MAIN, B_AUX = 20000, 2000
MIN_VALID_BLOCKS = 30
NO_NEW_SEND_MIN, CANCEL_MIN, POLL_END_MIN, WINDOW_MIN = 80, 90, 110, 120


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write_once(path, text):
    with Path(path).open("x", encoding="utf-8") as f:
        f.write(text)


def config():
    """resolution.py with the store, manifest and batch list of this comparison; prompts and settings unchanged."""
    r = _load("resolution_heldout", "resolution.py")
    r.CANON, r.MANIFEST = STORE, MANIFEST
    r.CLOSED = {m: r.CLOSED[m] for m in MODELS}
    r.BATCHES, r.AB_SERIES, r.OPEN = BATCHES, (), {}
    r.CAP_USD = dict(CAP_USD)
    return r


def now():
    return dt.datetime.now(dt.timezone.utc)


# ---------------------------------------------------------------- sample

def candidates(days, used):
    """Start positions under the primary rule, inside WINDOW, sharing no date with the primary pre/recent blocks."""
    L, SHIFT = 21, 250
    return [i for i in range(SHIFT + 10, len(days) - L - 10)
            if WINDOW[0] <= days[i] and days[i + L - 1] <= WINDOW[1] and not (set(days[i:i + L]) & used)]


def draw(rng, elig, n=TARGET, attempts=ATTEMPTS, L=21):
    """The primary draw_blocks packing; if n never fits, the largest packing found (first one on ties)."""
    best = []
    for _ in range(attempts):
        got = []
        for i in rng.permutation(elig):
            if all(abs(int(i) - j) >= L for j in got):
                got.append(int(i))
                if len(got) == n:
                    return sorted(got), True
        if len(got) > len(best):
            best = got
    return sorted(best), False


def prepare():
    import numpy as np
    r = config()
    if STORE.exists() or MANIFEST.exists():
        raise SystemExit("Prepared input exists; the sample is drawn once and never redrawn")
    primary_man = json.loads((HERE / "resolution-manifest.json").read_text())
    if sha(PRIMARY / "daily4.json") != primary_man["daily4_sha256"] or sha(PRIMARY / "truth.json") != primary_man["truth_sha256"]:
        raise SystemExit("Primary calendar or sample differs from resolution-manifest.json")
    d = json.loads((PRIMARY / "daily4.json").read_text())
    T0 = json.loads((PRIMARY / "truth.json").read_text())
    days = d["days"]
    used = {x for b in T0["blocks"] for x in b["dates"]}
    elig = candidates(days, used)
    starts, reached = draw(np.random.default_rng(SEED_SAMPLE), elig)
    if len(starts) < MINIMUM:
        raise SystemExit(f"Only {len(starts)} blocks fit (< {MINIMUM}); nothing is prepared or sent")
    blocks = [{"period": "heldout", "start": i, "dates": days[i:i + 21]} for i in starts]
    assert not ({x for b in blocks for x in b["dates"]} & used)
    asked = r.used_dates(BASE)
    gaps = [(dt.date.fromisoformat(b["dates"][j + 1]) - dt.date.fromisoformat(b["dates"][j])).days for b in blocks for j in range(20)]
    T = {"seed": SEED_SAMPLE, "daily4_sha256": sha(PRIMARY / "daily4.json"), "blocks": blocks,
         "overlap_with_earlier_questions": {"dates_in_blocks": len(blocks) * 21, "asked_before": sum(x in asked for b in blocks for x in b["dates"]),
                                            "n_earlier_dates": len(asked)},
         "calendar_gap_days": {str(g): gaps.count(g) for g in sorted(set(gaps))}}
    rows = [{"id": f"{x}|{k}|num", "prompt": r.Q_CLOSED.format(label=r.SERIES[k][1], d=x)}
            for b in blocks for k in SERIES_ORDER for x in b["dates"]]
    if len({row["id"] for row in rows}) != len(rows):
        raise SystemExit("duplicate ids")
    STORE.mkdir(parents=True)
    shutil.copyfile(PRIMARY / "daily4.json", STORE / "daily4.json")
    if sha(STORE / "daily4.json") != primary_man["daily4_sha256"]:
        raise SystemExit("Copy mismatch")
    write_once(STORE / "truth.json", json.dumps(T))
    write_once(STORE / "prompts-closed.jsonl", "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows))
    write_once(STORE / "prompts-open.jsonl", "")
    bounds = {m: {b: dict(r.bound(m, list(r.requests_of(STORE, m, b))), request_hash=r.request_hash(m, list(r.requests_of(STORE, m, b))))
                  for b in BATCHES} for m in MODELS}
    man = {"spec": "heldout-dates-plan-20261116.md", "spec_sha256": sha(HERE / "heldout-dates-plan-20261116.md"),
           "seed": SEED_SAMPLE, "window": list(WINDOW), "target_blocks": TARGET, "minimum_blocks": MINIMUM, "attempts": ATTEMPTS,
           "target_reached": reached, "n_blocks": len(blocks), "n_candidates": len(elig),
           "block_starts": starts, "first_dates": [b["dates"][0] for b in blocks], "last_dates": [b["dates"][-1] for b in blocks],
           "n_blocks_before_gap_split": sum(b["dates"][0] < GAP_SPLIT for b in blocks), "gap_split": GAP_SPLIT,
           "overlap_with_primary_dates": 0, "overlap_with_earlier_questions": T["overlap_with_earlier_questions"],
           "calendar_gap_days": T["calendar_gap_days"], "n_per_model": len(rows),
           "primary_manifest_sha256": sha(HERE / "resolution-manifest.json"),
           "daily4_sha256": sha(STORE / "daily4.json"), "truth_sha256": sha(STORE / "truth.json"),
           "prompts_closed_sha256": sha(STORE / "prompts-closed.jsonl"), "prompts_open_sha256": sha(STORE / "prompts-open.jsonl"),
           "closed_models": {m: {"provider": r.CLOSED[m][0], "settings": r.CLOSED[m][1], "max_output_tokens": r.CLOSED[m][2],
                                 "price_in_out": [r.CLOSED[m][3], r.CLOSED[m][4]], "boundary": r.CLOSED[m][5]} for m in MODELS},
           "resend_rounds": 1, "cap_usd": CAP_USD, "closed_send_approved": {"anthropic": True, "openai": True},
           "cost_bound_usd": bounds, "window_minutes": {"no_new_send": NO_NEW_SEND_MIN, "cancel": CANCEL_MIN, "window": WINDOW_MIN},
           "bootstrap": {"main": B_MAIN, "aux": B_AUX, "seed": SEED_BOOT},
           "analysis_code_sha256": sha(HERE / "resolution.py"), "scoring_code_sha256": sha(HERE / "encompassing_rcrt.py"),
           "critical_review_code_sha256": sha(HERE / "critical_review.py")}
    write_once(MANIFEST, json.dumps(man, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({k: man[k] for k in ("n_blocks", "target_reached", "n_candidates", "n_per_model", "overlap_with_earlier_questions",
                                          "n_blocks_before_gap_split")}))


def check(r=None):
    r = r or config()
    man = r.check_fixed(STORE)
    for name, key in (("resolution.py", "analysis_code_sha256"), ("encompassing_rcrt.py", "scoring_code_sha256"),
                      ("critical_review.py", "critical_review_code_sha256"), ("heldout-dates-plan-20261116.md", "spec_sha256")):
        if sha(HERE / name) != man[key]:
            raise SystemExit(f"Hash mismatch: {name}; nothing is sent or scored")
    for m in MODELS:
        for b in BATCHES:
            rows = list(r.requests_of(STORE, m, b))
            fixed = man["cost_bound_usd"][m][b]
            if r.request_hash(m, rows) != fixed["request_hash"] or r.bound(m, rows) != {k: v for k, v in fixed.items() if k != "request_hash"}:
                raise SystemExit(f"{m}:{b} requests differ from the manifest")
    return man


# ---------------------------------------------------------------- sending

def window(model):
    f = STORE / f"window-{model}.json"
    if not f.exists():
        raise SystemExit("Declare the two-hour window first (after the #19 reservation readback)")
    w = json.loads(f.read_text())
    return dt.datetime.fromisoformat(w["start_utc"])


def code_lock():
    """The adapter is fixed by the reviewed PR: sending and scoring run only from a clean tree at a commit on origin/main."""
    import subprocess
    git = lambda *a: subprocess.check_output(["git", "-C", str(HERE), *a], text=True).strip()
    # Only the fixed inputs (code, spec, manifest) are locked; results and logs written by the run are not.
    if git("status", "--porcelain", "--", str(HERE)):
        raise SystemExit("papers/memory/experiments has uncommitted changes; nothing is sent or scored")
    head = git("rev-parse", "HEAD")
    if subprocess.run(["git", "-C", str(HERE), "merge-base", "--is-ancestor", head, "origin/main"]).returncode != 0:
        raise SystemExit("HEAD is not on origin/main (the reviewed and merged code); nothing is sent or scored")
    return {"commit": head, "adapter_code_sha256": sha(__file__)}


def declare(model, start_utc):
    """start_utc: the start time written in the #19 reservation comment (ISO 8601 with offset); it may not lie in the future
    or more than 15 minutes in the past, so the window cannot be shifted after the reservation."""
    r = config()
    check(r)
    lock = code_lock()
    start = dt.datetime.fromisoformat(start_utc).astimezone(dt.timezone.utc)
    if not (now() - dt.timedelta(minutes=15) <= start <= now()):
        raise SystemExit("The reservation start must be within the last 15 minutes; nothing is declared")
    w = {"model": model, "start_utc": start.isoformat(), **lock,
         **{f"{k}_utc": (start + dt.timedelta(minutes=v)).isoformat() for k, v in
            (("no_new_send", NO_NEW_SEND_MIN), ("cancel", CANCEL_MIN), ("deadline", WINDOW_MIN))}}
    write_once(STORE / f"window-{model}.json", json.dumps(w, indent=1) + "\n")
    print(json.dumps(w))


def reserve(model):
    r = config()
    check(r)
    for b in BATCHES:
        if not (STORE / f"reserve-{model}-{b}.json").exists():
            r.reserve(STORE, model, b)


def ledger():
    f = STORE / "batches.json"
    return json.loads(f.read_text()) if f.exists() else {}


def wait_terminal(r, model, batch, start, deadline_min=POLL_END_MIN):
    """Poll until terminal; request cancellation at CANCEL_MIN; stop polling at deadline_min (reservation is kept)."""
    key = f"{model}:{batch}"
    while True:
        v = ledger().get(key, {})
        if "final_status" in v:
            return v
        t = now()
        if t >= start + dt.timedelta(minutes=deadline_min):
            return v
        if t >= start + dt.timedelta(minutes=CANCEL_MIN) and not v.get("cancel_requested_utc"):
            try:
                r.cancel(STORE, model, batch)
            except Exception as exc:  # a terminal race or network error must not stop recovery
                print("CANCEL_RETRY", type(exc).__name__, flush=True)
        try:
            r.fetch(STORE)
        except Exception as exc:
            print("FETCH_RETRY_READ_ONLY", type(exc).__name__, flush=True)
        time.sleep(20)


def execute(model):
    import anthropic
    import openai
    r = config()
    check(r)
    start = window(model)
    if code_lock()["adapter_code_sha256"] != json.loads((STORE / f"window-{model}.json").read_text())["adapter_code_sha256"]:
        raise SystemExit("Adapter changed after the window was declared; nothing is sent")
    oa, an = openai.OpenAI, anthropic.Anthropic
    openai.OpenAI = lambda *a, **k: oa(*a, timeout=30, max_retries=0, **k)
    anthropic.Anthropic = lambda *a, **k: an(*a, timeout=30.0, max_retries=0, **k)
    sequence = list(BATCHES)
    for i, batch in enumerate(sequence + ["retry1"]):
        v = ledger().get(f"{model}:{batch}", {})
        if batch == "retry1" and "final_status" not in v:
            states = [ledger().get(f"{model}:{b}", {}) for b in BATCHES]
            if any("final_status" not in s or s.get("cancel_requested_utc") for s in states):
                break
            if not (STORE / f"requests-{model}-retry1.jsonl").exists():
                r.retry(STORE, model, 1)
            if not (STORE / f"requests-{model}-retry1.jsonl").read_text().strip():
                print("no format-invalid answers; no resend", flush=True)
                break
            if not (STORE / f"reserve-{model}-retry1.json").exists():
                r.reserve(STORE, model, "retry1")
        if "final_status" in v:
            continue
        if "batch" not in v:
            if now() >= start + dt.timedelta(minutes=NO_NEW_SEND_MIN):
                print(f"NO_NEW_SEND after {NO_NEW_SEND_MIN} min: {batch} not sent; the model is not acquired in time", flush=True)
                record_unscored(model, "時間内に完了せず未取得")
                return
            r.submit(STORE, model, batch)
        v = wait_terminal(r, model, batch, start)
        if "final_status" not in v or v.get("cancel_requested_utc"):
            print("INCOMPLETE", batch, json.dumps(v), flush=True)
            record_unscored(model, "時間内に完了せず未取得")
            return
        print("BATCH_FINAL", batch, v["final_status"], json.dumps(r.usage_of(STORE, model, batch)), flush=True)
    print("STATUS", json.dumps(acquisition_status(model)), flush=True)


def acquisition_status(model):
    L = ledger()
    rows = {b: L.get(f"{model}:{b}", {}) for b in BATCHES + ("retry1",)}
    retry_built = (STORE / f"requests-{model}-retry1.jsonl").exists()
    retry_needed = retry_built and bool((STORE / f"requests-{model}-retry1.jsonl").read_text().strip())
    terminal_ok = lambda v: v.get("final_status") in ("ended", "completed") and not v.get("cancel_requested_utc")
    complete = all(terminal_ok(rows[b]) for b in BATCHES) and retry_built and (not retry_needed or terminal_ok(rows["retry1"]))
    return {"complete": complete, "retry_built": retry_built, "retry_needed": retry_needed,
            "batches": {b: {k: v.get(k) for k in ("batch", "final_status", "valid", "n", "cancel_requested_utc")} for b, v in rows.items() if v}}


# ---------------------------------------------------------------- scoring

def fit_paired(enc, ycell, idx, dates, A, W):
    """Point and bootstrap draws for the four tiers on fixed blocks with weights W (reps, n_blocks)."""
    pt, bt, _, _ = enc.fit_encompassing_single(ycell, idx, dates, A, W)
    return pt, bt


def score_answers(answers, store=STORE, primary_answers=None):
    """Scores one model's answers on the held-out blocks (dict id -> value). Returns the result dict."""
    import numpy as np
    enc = _load("enc_heldout", "encompassing_rcrt.py")
    crit = _load("crit_heldout", "critical_review.py")
    d = json.loads((store / "daily4.json").read_text())
    T = json.loads((store / "truth.json").read_text())
    days = d["days"]
    blocks = T["blocks"]
    I = np.array([b["start"] for b in blocks])[:, None] + np.arange(enc.L)
    nb = len(blocks)
    W = {B_MAIN: enc.boot_weights(np.random.default_rng(SEED_BOOT), nb, B_MAIN),
         B_AUX: enc.boot_weights(np.random.default_rng(SEED_BOOT), nb, B_AUX)}
    y = {k: np.asarray(d[k], float) for k in SERIES_ORDER}
    A = {k: np.array([[answers.get(f"{x}|{k}|num", np.nan) for x in b["dates"]] for b in blocks], float) for k in SERIES_ORDER}
    keep = {k: (np.isfinite(A[k]) & np.isfinite(y[k][I])).sum(1) >= 18 for k in SERIES_ORDER}
    dates = lambda Ix: [[days[i] for i in row] for row in Ix]
    out = {"n_blocks": nb, "answer_matrix_sha256": {k: hashlib.sha256(A[k].tobytes()).hexdigest() for k in SERIES_ORDER},
           "cells": {}, "differences": {}, "hypotheses": {}, "simultaneous": {}, "description": {}}
    fits = {}
    for k in SERIES_ORDER:
        n_valid = int(keep[k].sum())
        cell = {"n_valid_blocks": n_valid, "n_missing_answers": int(np.isnan(A[k]).sum())}
        if n_valid < MIN_VALID_BLOCKS:
            out["cells"][k] = cell | {"label": "UD"}
            continue
        Ik, Ak = I[keep[k]], A[k][keep[k]]
        for reps in (B_MAIN, B_AUX):
            pt, bt = fit_paired(enc, y[k][Ik], Ik, dates(Ik), Ak, W[reps][:, keep[k]])
            label, ci = enc.gate_from_boot(bt)
            cell[f"B{reps}"] = {"label": label, "tiers": {t: {"point": enc.clean_float(pt[t]), "ci": [enc.clean_float(c) for c in ci[t]]} for t in enc.TIERS}}
            fits[(k, reps)] = (pt, bt)
        err = np.abs(Ak - y[k][Ik]) * 100
        cell["medae_bp"], cell["mae_bp_mean"] = float(np.nanmedian(err)), float(np.nanmean(err))
        # 250-observation shift control: flag only on the detected tier's lower bound
        lab = cell[f"B{B_MAIN}"]["label"]
        tier = {"above_year": "Y", "above_monthly": "M", "above_weekly": "W"}.get(lab)
        Is = Ik - enc.SHIFT
        ps, bs = fit_paired(enc, y[k][Is], Is, dates(Is), Ak, W[B_MAIN][:, keep[k]])
        cell["control_shift250"] = {t: {"point": enc.clean_float(ps[t]), "ci": [enc.pct(bs[t], 2.5), enc.pct(bs[t], 97.5)]} for t in enc.TIERS}
        cell["control_shift250_flag"] = None if tier is None else bool(enc.pct(bs[tier], 2.5) > 0)
        # residual correlation and amplitude ratio (analysis 4 of the revision spec)
        ok = np.isfinite(Ak) & np.isfinite(y[k][Ik])
        ym, ry, syy, _ = enc.precompute_encompassing(y[k][Ik], Ik, dates(Ik), ok)
        rk = {}
        for t in ("Y", "M", "W"):
            Q_ra = residual_answers(enc, y[k][Ik], Ik, dates(Ik), ok, Ak, t)
            cross = float(np.einsum("nl,nl->", ry[t], np.where(ok, Ak, 0.0)))
            saa, syy_t = float((Q_ra ** 2).sum()), float(syy[t].sum())
            rk[t] = {"rho": cross / math.sqrt(saa * syy_t) if saa > 1e-24 and syy_t > 1e-24 else None,
                     "kappa": math.sqrt(saa / syy_t) if syy_t > 1e-24 else None}
        cell["rho_kappa"] = rk
        # descriptive period split
        early = np.array([b["dates"][0] < GAP_SPLIT for b in blocks])[keep[k]]
        cell["period_split"] = {}
        for name, sel in (("before_2022_10", early), ("from_2022_10", ~early)):
            if sel.sum() >= 2:
                pp, bp = fit_paired(enc, y[k][Ik[sel]], Ik[sel], dates(Ik[sel]), Ak[sel], W[B_AUX][:, keep[k]][:, sel])
                cell["period_split"][name] = {"n_blocks": int(sel.sum()), "descriptive_only": True,
                                              **{t: {"point": enc.clean_float(pp[t]), "ci": [enc.pct(bp[t], 2.5), enc.pct(bp[t], 97.5)]} for t in enc.TIERS}}
            else:
                cell["period_split"][name] = {"n_blocks": int(sel.sum())}
        out["cells"][k] = cell
    for other in ("JP10Y", "DE10Y", "FR10Y"):
        both = keep["US10Y"] & keep[other]
        entry = {"n_common_blocks": int(both.sum())}
        if both.sum() >= MIN_VALID_BLOCKS:
            Ic = I[both]
            for reps in (B_MAIN, B_AUX):
                p1, b1 = fit_paired(enc, y["US10Y"][Ic], Ic, dates(Ic), A["US10Y"][both], W[reps][:, both])
                p2, b2 = fit_paired(enc, y[other][Ic], Ic, dates(Ic), A[other][both], W[reps][:, both])
                entry[f"B{reps}"] = {t: {"point": enc.clean_float(p1[t] - p2[t]), "ci": [enc.pct(b1[t] - b2[t], 2.5), enc.pct(b1[t] - b2[t], 97.5)]} for t in enc.TIERS}
                if other == "JP10Y" and reps == B_MAIN:
                    fits["US-JP"] = (p1["W"] - p2["W"], b1["W"] - b2["W"])
        else:
            entry["undecidable"] = True
        out["differences"][f"US10Y-{other}"] = entry
    # confirmatory hypotheses (marginal rule; the B=2000 reading is reported alongside)
    us = out["cells"]["US10Y"]
    if us.get("label") == "UD":
        out["hypotheses"]["H1"] = {"verdict": "評価不能", "reason": "US10Y UD"}
    else:
        lo = {t: us[f"B{B_MAIN}"]["tiers"][t]["ci"][0] for t in enc.TIERS}
        ok1 = all(lo[t] > 0 for t in enc.TIERS)
        out["hypotheses"]["H1"] = {"verdict": "再現した" if ok1 else "再現しなかった", "lowers": lo,
                                   "W_point": us[f"B{B_MAIN}"]["tiers"]["W"]["point"],
                                   "note": "区間がゼロを含む" if not ok1 and us[f"B{B_MAIN}"]["tiers"]["W"]["point"] > 0 and lo["W"] <= 0 else None,
                                   "label": us[f"B{B_MAIN}"]["label"], "B2000_label": us[f"B{B_AUX}"]["label"]}
    dj = out["differences"]["US10Y-JP10Y"]
    if out["cells"]["JP10Y"].get("label") == "UD" or us.get("label") == "UD" or dj.get("undecidable"):
        out["hypotheses"]["H2"] = {"verdict": "評価不能", "reason": "US10Y or JP10Y UD, or fewer than 30 common blocks"}
    else:
        lo2 = dj[f"B{B_MAIN}"]["W"]["ci"][0]
        out["hypotheses"]["H2"] = {"verdict": "再現した" if lo2 > 0 else "再現しなかった", "lower": lo2,
                                   "point": dj[f"B{B_MAIN}"]["W"]["point"], "B2000_lower": dj[f"B{B_AUX}"]["W"]["ci"][0]}
    # simultaneous family of this model (US four tiers + US-JP weekly difference), same weights, max |t| 95% point
    if ("US10Y", B_MAIN) in fits and "US-JP" in fits:
        pt, bt = fits[("US10Y", B_MAIN)]
        point = np.array([pt[t] for t in enc.TIERS] + [fits["US-JP"][0]])
        draws = np.column_stack([bt[t] for t in enc.TIERS] + [fits["US-JP"][1]])
        out["_family"] = (point, draws)
    if "_family" in out and not np.any(out["_family"][1].std(0, ddof=1) > 1e-12):
        out["simultaneous"]["model_family_5"] = {"undefined": "bootstrap draws have no variation"}
    elif "_family" in out:
        point, draws = out["_family"]
        q, lo_s, hi_s = crit.simultaneous(point, draws)
        out["simultaneous"]["model_family_5"] = {"max_statistic_95": q, "names": [*[f"US10Y|{t}" for t in enc.TIERS], "US10Y-JP10Y|W"],
                                                 "lower": lo_s.tolist(), "upper": hi_s.tolist(),
                                                 "H1_all_lower_positive": bool(np.all(lo_s[:4] > 0)), "H2_lower_positive": bool(lo_s[4] > 0)}
    if primary_answers is not None:
        out["description"]["with_primary_60"] = combined_with_primary(enc, d, primary_answers, answers, blocks)
    return out


def residual_answers(enc, yb, Ik, dates_k, ok, Ak, tier):
    import numpy as np
    out = np.zeros(Ak.shape)
    for bi in range(len(Ak)):
        y_ok = np.isfinite(yb[bi])
        m = ok[bi] & y_ok
        t_full, ys = enc.block_local_yardsticks_21(yb[bi], Ik[bi], dates_k[bi], y_ok)
        Z = np.column_stack([np.ones((m.sum(), 1)), t_full[m][:, None], *[v[m] for v in ys["Y"]]])
        if tier in ("M", "W"):
            Z = np.column_stack([Z, *[v[m] for v in ys["M"]]])
        if tier == "W":
            Z = np.column_stack([Z, *[v[m] for v in ys["W"]]])
        out[bi, m] = enc.resid(enc.orthonormal_basis(Z), Ak[bi][m])
    return out


def combined_with_primary(enc, d, primary_answers, answers, blocks):
    import numpy as np
    T0 = json.loads((PRIMARY / "truth.json").read_text())
    pre = [b for b in T0["blocks"] if b["period"] == "pre"]
    allb = pre + blocks
    I = np.array([b["start"] for b in allb])[:, None] + np.arange(enc.L)
    days = d["days"]
    W = enc.boot_weights(np.random.default_rng(SEED_BOOT), len(allb), B_AUX)
    out = {}
    for k in SERIES_ORDER:
        A = np.array([[(primary_answers if bi < len(pre) else answers).get(f"{x}|{k}|num", np.nan) for x in b["dates"]]
                      for bi, b in enumerate(allb)], float)
        keep = (np.isfinite(A) & np.isfinite(np.asarray(d[k], float)[I])).sum(1) >= 18
        if keep.sum() < MIN_VALID_BLOCKS:
            out[k] = {"n_valid_blocks": int(keep.sum()), "label": "UD"}
            continue
        Ik = I[keep]
        pt, bt, _, _ = enc.fit_encompassing_single(np.asarray(d[k], float)[Ik], Ik, [[days[i] for i in row] for row in Ik], A[keep], W[:, keep])
        label, ci = enc.gate_from_boot(bt)
        out[k] = {"n_valid_blocks": int(keep.sum()), "label": label, "descriptive_only": True,
                  "tiers": {t: {"point": enc.clean_float(pt[t]), "ci": ci[t]} for t in enc.TIERS}}
    return out


def result_doc(man):
    return json.loads(RESULT.read_text()) if RESULT.exists() else {
        "spec": man["spec"], "manifest_sha256": sha(MANIFEST),
        "scoring_code_sha256": sha(HERE / "encompassing_rcrt.py"), "models": {}}


def acquisition_record(r, model):
    latest = r.closed_answers(STORE, model, with_status=True)
    wf = STORE / f"window-{model}.json"
    return {"model": model, "window": json.loads(wf.read_text()) if wf.exists() else None,
            "acquisition": acquisition_status(model),
            "usage": {b: r.usage_of(STORE, model, b) for b in BATCHES + ("retry1",)},
            "final_status_counts": {s: sum(v[0] == s for v in latest.values()) for s in sorted({v[0] for v in latest.values()})}}


def clean(x):
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def save_entry(man, model, entry):
    entry = clean(entry)
    out = result_doc(man)
    if model in out["models"]:
        raise SystemExit("This model is already recorded; earlier results are preserved")
    out["models"][model] = entry
    RESULT.write_text(json.dumps(out, indent=1, ensure_ascii=False, allow_nan=False) + "\n")
    return out


def record_unscored(model, reason):
    """Not acquired / not completed / scored too late: both hypotheses are 評価不能 and the acquisition record is kept."""
    r = config()
    man = check(r)
    entry = acquisition_record(r, model) | {
        "scored": False, "reason": reason, "recorded_utc": now().isoformat(), "recorded_code": code_lock(),
        "hypotheses": {h: {"verdict": "評価不能", "reason": reason} for h in ("H1", "H2")}}
    save_entry(man, model, entry)
    print(json.dumps({"model": model, "recorded": reason}, ensure_ascii=False))


def score(model):
    import numpy as np
    r = config()
    man = check(r)
    lock = code_lock()
    start = window(model)
    deadline = start + dt.timedelta(minutes=WINDOW_MIN)
    status = acquisition_status(model)
    if not status["complete"]:
        raise SystemExit(f"{model}: batches are not all terminal and uncancelled; not scored ({json.dumps(status)}). "
                         "Use record-unscored to keep the acquisition record.")
    if now() >= deadline:
        return record_unscored(model, "時間内に採点・保存が終わらず評価不能")
    answers = r.closed_answers(STORE, model)
    rp = _load("resolution_heldout_primary", "resolution.py")
    primary_answers = rp.closed_answers(PRIMARY, model)
    res = score_answers(answers, STORE, primary_answers)
    family = res.pop("_family", None)
    if now() >= deadline:  # the window covers scoring and saving: a late score is not a result within the window
        return record_unscored(model, "時間内に採点・保存が終わらず評価不能")
    rows = [json.loads(l) for b in BATCHES + ("retry1",) if (STORE / f"answers-closed-{model}-{b}.jsonl").exists()
            for l in (STORE / f"answers-closed-{model}-{b}.jsonl").read_text().splitlines()]
    entry = acquisition_record(r, model) | {"scored": True, "served_models": sorted({x["model"] for x in rows if x.get("model")}),
                                            "scored_utc": now().isoformat(), "scored_code": lock, **res}
    if family is not None:
        np.savez(STORE / f"family-{model}.npz", point=family[0], draws=family[1])
    out = save_entry(man, model, entry)
    both = [m for m in MODELS if (STORE / f"family-{m}.npz").exists() and out["models"].get(m, {}).get("scored")]
    if len(both) == 2:
        fam = {m: np.load(STORE / f"family-{m}.npz") for m in both}
        point = np.concatenate([fam[m]["point"] for m in both])
        draws = np.concatenate([fam[m]["draws"] for m in both], axis=1)  # same SEED_BOOT weights over the same blocks
        crit = _load("crit_heldout2", "critical_review.py")
        q, lo, hi = crit.simultaneous(point, draws)
        out["simultaneous_family_10"] = {"models": both, "max_statistic_95": q, "lower": lo.tolist(), "upper": hi.tolist(),
                                         **{m: {"H1_all_lower_positive": bool(np.all(lo[i*5:i*5+4] > 0)), "H2_lower_positive": bool(lo[i*5+4] > 0)}
                                            for i, m in enumerate(both)}}
        RESULT.write_text(json.dumps(out, indent=1, ensure_ascii=False, allow_nan=False) + "\n")
    print(json.dumps({"model": model, "hypotheses": res["hypotheses"], "simultaneous": res["simultaneous"]}, ensure_ascii=False, indent=1))


def selftest(outp):
    """Synthetic answers from reference values only (daily + 2 bp noise for US, week_iso for JP): exercises the scoring path."""
    import numpy as np
    if not STORE.exists():
        raise SystemExit("Run prepare first")
    d = json.loads((STORE / "daily4.json").read_text())
    T = json.loads((STORE / "truth.json").read_text())
    rng = np.random.default_rng(1)
    ix = {x: i for i, x in enumerate(d["days"])}
    answers = {}
    for b in T["blocks"]:
        for x in b["dates"]:
            for k in SERIES_ORDER:
                v = d[k][ix[x]]
                answers[f"{x}|{k}|num"] = float(v + rng.normal(0, .02)) if k == "US10Y" else float(np.mean(d[k][ix[x] - 2: ix[x] + 3]))
    res = score_answers(answers)
    res.pop("_family", None)
    Path(outp).write_text(json.dumps(res, indent=1, ensure_ascii=False, allow_nan=False) + "\n")
    print(json.dumps(res["hypotheses"], ensure_ascii=False))


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    cmd, *args = sys.argv[1:]
    if cmd == "prepare" and not args:
        return prepare()
    if cmd == "check" and not args:
        return print(json.dumps({k: v for k, v in check().items() if k in ("n_blocks", "n_per_model", "target_reached")}))
    if cmd == "selftest" and len(args) == 1:
        return selftest(args[0])
    if cmd == "declare" and len(args) == 2 and args[0] in MODELS:
        return declare(*args)
    if cmd == "record-unscored" and len(args) == 2 and args[0] in MODELS:
        return record_unscored(*args)
    if cmd in ("reserve", "execute", "score", "plan") and len(args) == 1 and args[0] in MODELS:
        if cmd == "plan":
            r = config(); check(r)
            return [print(args[0], b, json.dumps(r.bound(args[0], list(r.requests_of(STORE, args[0], b))))) for b in BATCHES]
        return {"reserve": reserve, "execute": execute, "score": score}[cmd](args[0])
    if cmd == "cancel" and len(args) == 2 and args[0] in MODELS and args[1] in BATCHES + ("retry1",):
        r = config(); check(r)
        return r.cancel(STORE, *args)
    if cmd in ("fetch", "usage") and not args:
        r = config(); check(r)
        return getattr(r, cmd)(STORE)
    raise SystemExit(f"Unsupported command: {cmd} {args}")


if __name__ == "__main__":
    main()
