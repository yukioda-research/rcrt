"""Approved post-hoc sensitivity check (Confirmation A) for Opus 4.5 on US10Y without 'constant maturity'.

prepare | preflight | declare | plan MODEL | reserve MODEL BATCH | execute BATCH | fetch | usage | cancel MODEL BATCH | score
Spec: prompt-checks-plan-20261113.md (2026-11-14 owner update).
Separate store (~/.local/share/academic-research/memory-us-label-check-20261114); primary store strictly read-only.
"""
from __future__ import annotations

import datetime as dt
import importlib.util
import json
import math
import shutil
import signal
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = Path.home() / ".local/share/academic-research"
PRIMARY = BASE / "jgb-rate-memory-resolution-20261110"
STORE = BASE / "memory-us-label-check-20261114"
MANIFEST = HERE / "us-label-check-manifest-20261114.json"
RESULT = HERE.parent / "results/us-label-check-20261114.json"

OPUS = "claude-opus-4-5-20251101"
SERIES = "US10Y"
BATCH = "num-" + SERIES
OLD_LABEL = "US 10-year Treasury constant maturity yield"
NEW_LABEL = "US 10-year government bond (Treasury) yield"

WINDOW_HOURS = 2
MAX_USD = 4.91
PROJECTION_MAX_USD = 2.0


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def write_once(path: Path, value: str) -> None:
    with Path(path).open("x", encoding="utf-8") as f:
        f.write(value)


def config():
    r = _load("res_us_label", HERE / "resolution.py")
    r.CANON = STORE
    r.MANIFEST = MANIFEST
    r.SERIES = {SERIES: ("YIELD_US_10Y", NEW_LABEL)}
    r.CLOSED = {OPUS: r.CLOSED[OPUS]}
    r.BATCHES = (BATCH,)
    r.AB_SERIES = ()
    r.OPEN = {}
    r.CAP_USD = {"anthropic": MAX_USD}
    return r, STORE


def check(r):
    man = r.check_fixed(r.CANON)
    if r.sha(__file__) != man["adapter_code_sha256"] or r.sha(HERE / "resolution.py") != man["analysis_code_sha256"]:
        raise SystemExit("Code hash mismatch: inputs must be reviewed before execution")
    return man


def prepare():
    r, store = config()
    if store.exists() or MANIFEST.exists():
        raise SystemExit("Prepared input exists; do not redraw or overwrite")
    store.mkdir(parents=True)
    hashes = {}
    for name in ("daily4.json", "truth.json"):
        hashes["primary/" + name] = r.sha(PRIMARY / name)
        shutil.copyfile(PRIMARY / name, store / name)
        if r.sha(store / name) != hashes["primary/" + name]:
            raise ValueError("Copy mismatch")

    hashes["primary/prompts-closed.jsonl"] = r.sha(PRIMARY / "prompts-closed.jsonl")
    out_rows = []
    for line in (PRIMARY / "prompts-closed.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if not row["id"].endswith(f"|{SERIES}|num"):
            continue
        date = row["id"].split("|")[0]
        expected_old = r.Q_CLOSED.format(label=OLD_LABEL, d=date)
        if row["prompt"] != expected_old:
            raise ValueError(f"Unexpected primary prompt format for {row['id']}")
        new_prompt = r.Q_CLOSED.format(label=NEW_LABEL, d=date)
        if new_prompt.replace(NEW_LABEL, OLD_LABEL) != row["prompt"]:
            raise ValueError(f"Round-trip prompt check failed for {row['id']}")
        out_rows.append({"id": row["id"], "prompt": new_prompt})

    write_once(store / "prompts-closed.jsonl", "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in out_rows))
    write_once(store / "prompts-open.jsonl", "")

    rows = list(r.requests_of(store, OPUS, BATCH))
    req_hash = r.request_hash(OPUS, rows)
    bound = r.bound(OPUS, rows)
    if len(rows) != 1575:
        raise SystemExit(f"Expected 1575 requests, got {len(rows)}")
    if bound["max_usd"] > MAX_USD:
        raise SystemExit(f"Bound {bound['max_usd']} exceeds MAX_USD {MAX_USD}")

    for s_code in ("JP10Y", "US10Y", "DE10Y", "FR10Y"):
        p_ans = PRIMARY / f"answers-closed-{OPUS}-num-{s_code}.jsonl"
        hashes[f"primary/{p_ans.name}"] = r.sha(p_ans)

    man = {
        "spec": "prompt-checks-plan-20261113.md",
        "series": SERIES,
        "old_label": OLD_LABEL,
        "new_label": NEW_LABEL,
        "model": OPUS,
        "window_hours": WINDOW_HOURS,
        "source_hashes": hashes,
        "primary_manifest_sha256": r.sha(HERE / "resolution-manifest.json"),
        "analysis_code_sha256": r.sha(HERE / "resolution.py"),
        "adapter_code_sha256": r.sha(__file__),
        "n_per_model": len(rows),
        "resend_rounds": 0,
        "closed_send_approved": {"anthropic": True, "openai": False},
        "cap_usd": r.CAP_USD,
        "cost_bound_usd": {OPUS: {BATCH: dict(bound, request_hash=req_hash)}},
    }
    for file, key in (
        ("daily4.json", "daily4_sha256"),
        ("truth.json", "truth_sha256"),
        ("prompts-open.jsonl", "prompts_open_sha256"),
        ("prompts-closed.jsonl", "prompts_closed_sha256"),
    ):
        man[key] = r.sha(store / file)

    write_once(MANIFEST, json.dumps(man, indent=2, ensure_ascii=False) + "\n")
    print("prepared", len(rows), bound, req_hash)


def preflight():
    import asyncio
    import anthropic

    r, store = config()
    check(r)
    rows = list(r.requests_of(store, OPUS, BATCH))
    req_hash = r.request_hash(OPUS, rows)
    target = store / "cost-projection.json"
    if target.exists():
        saved = json.loads(target.read_text(encoding="utf-8"))
        if saved["request_hash"] != req_hash:
            raise SystemExit("Projection input mismatch")
        print(json.dumps(saved))
        return

    async def count():
        client = anthropic.AsyncAnthropic(timeout=30, max_retries=0)
        sem = asyncio.Semaphore(12)

        async def one(row):
            bd = r.body(OPUS, row)
            async with sem:
                res = await client.messages.count_tokens(
                    model=OPUS, messages=bd["messages"], output_config=bd["output_config"]
                )
            return res.input_tokens

        try:
            return await asyncio.gather(*(one(row) for row in rows))
        finally:
            await client.close()

    tokens = asyncio.run(count())
    usages = []
    sources = {}
    for path in sorted(PRIMARY.glob(f"raw-{OPUS}-num-*.jsonl")):
        sources[path.name] = r.sha(path)
        for line in path.read_text(encoding="utf-8").splitlines():
            raw = json.loads(line)
            msg = raw.get("result", {}).get("message")
            if msg and msg.get("usage"):
                usages.append(msg["usage"]["output_tokens"])
    if not usages:
        raise SystemExit("No saved output-usage basis")

    mean_out = sum(usages) / len(usages)
    projected = (sum(tokens) * 2.5 + mean_out * len(rows) * 12.5) / 1e6
    result = {
        "request_hash": req_hash,
        "input_tokens": sum(tokens),
        "n": len(rows),
        "mean_saved_numeric_output_tokens": mean_out,
        "source_hashes": sources,
        "projected_usd": projected,
        "projection_ceiling_usd": PROJECTION_MAX_USD,
    }
    write_once(target, json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))
    if projected > PROJECTION_MAX_USD:
        raise SystemExit(f"Projected spend {projected:.4f} exceeds {PROJECTION_MAX_USD}")


def declare():
    r, store = config()
    check(r)
    now = dt.datetime.now(dt.UTC).replace(microsecond=0)
    win = {"start_utc": now.isoformat(), "deadline_utc": (now + dt.timedelta(hours=WINDOW_HOURS)).isoformat()}
    write_once(store / "window.json", json.dumps(win, indent=2) + "\n")
    print("window", win["start_utc"], "->", win["deadline_utc"])


def deadline(store: Path) -> dt.datetime:
    f = store / "window.json"
    if not f.exists():
        raise SystemExit("Declare the two-hour window first")
    return dt.datetime.fromisoformat(json.loads(f.read_text(encoding="utf-8"))["deadline_utc"])


class Alarm(Exception):
    pass


def bounded(seconds: float, fn):
    def raise_alarm(*_):
        raise Alarm()

    old = signal.signal(signal.SIGALRM, raise_alarm)
    signal.alarm(max(1, int(seconds)))
    try:
        return fn()
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


def execute():
    import time
    import anthropic

    r, store = config()
    check(r)
    end = deadline(store)
    cancel_at = end - dt.timedelta(minutes=10)
    now = lambda: dt.datetime.now(dt.UTC)
    if now() >= end - dt.timedelta(minutes=20):
        raise SystemExit("New-send limit reached; nothing is sent")

    proj_f = store / "cost-projection.json"
    if not proj_f.exists():
        raise SystemExit("Token-count projection required before send")
    est = json.loads(proj_f.read_text(encoding="utf-8"))
    if est["request_hash"] != r.request_hash(OPUS, list(r.requests_of(store, OPUS, BATCH))) or est["projected_usd"] > PROJECTION_MAX_USD:
        raise SystemExit("Cost projection mismatch or exceeds cap")

    orig = anthropic.Anthropic
    anthropic.Anthropic = lambda *x, **kw: orig(*x, timeout=30.0, max_retries=0, **kw)
    r.submit(store, OPUS, BATCH)
    key = f"{OPUS}:{BATCH}"
    cancelled = False
    while now() < end:
        if not cancelled and now() >= cancel_at:
            try:
                bounded(60, lambda: r.cancel(store, OPUS, BATCH))
            except Exception as exc:
                print("CANCEL_ATTEMPT", type(exc).__name__, flush=True)
            cancelled = True
        limit = ((end if cancelled else cancel_at) - now()).total_seconds()
        if limit <= 1:
            continue
        try:
            bounded(limit, lambda: r.fetch(store))
        except Alarm:
            print("FETCH_STOPPED_AT_LIMIT", flush=True)
            continue
        except Exception as exc:
            print("FETCH_RETRY_READ_ONLY", type(exc).__name__, flush=True)
        ledger = json.loads((store / "batches.json").read_text(encoding="utf-8"))[key]
        if "final_status" in ledger:
            print("BATCH_USAGE", json.dumps(r.usage_of(store, OPUS, BATCH)), flush=True)
            print("BATCH_FINAL", ledger["final_status"], "within_deadline", now() < end, flush=True)
            return
        time.sleep(max(0, min(30, ((end if cancelled else cancel_at) - now()).total_seconds())))
    raise SystemExit("Deadline: batch not terminal; keep reservation and reconcile")


def clean(x):
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def answer_stats(np, T, primary_ans, check_ans, periods):
    ids = [f"{d}|{SERIES}|num" for b in T["blocks"] if b["period"] in periods for d in b["dates"]]
    both = [(primary_ans[i], check_ans[i]) for i in ids if i in primary_ans and i in check_ans]
    diff = np.abs(np.array([o - c for o, c in both])) * 100.0
    return {
        "n_requests": len(ids),
        "n_primary_valid": sum(i in primary_ans for i in ids),
        "n_check_valid": sum(i in check_ans for i in ids),
        "n_both_valid": len(both),
        "n_identical": int(sum(o == c for o, c in both)),
        "abs_diff_bp": {q: float(np.percentile(diff, v)) for q, v in (("median", 50), ("p90", 90), ("max", 100))} if both else None,
    }


def score():
    import numpy as np

    r, store = config()
    man = check(r)
    enc = _load("enc_us_label", HERE / "encompassing_rcrt.py")

    ans_file = store / f"answers-closed-{OPUS}-{BATCH}.jsonl"
    if not ans_file.exists():
        raise SystemExit(f"Missing answers file {ans_file}")

    ledger = json.loads((store / "batches.json").read_text(encoding="utf-8"))[f"{OPUS}:{BATCH}"]
    primary_ids = {v.get("batch") for v in json.loads((PRIMARY / "batches.json").read_text(encoding="utf-8")).values()}
    if ledger.get("batch") in primary_ids or ledger["request_hash"] != man["cost_bound_usd"][OPUS][BATCH]["request_hash"]:
        raise SystemExit("Ledger mismatch vs prepared request_hash")

    for s_code in ("JP10Y", "US10Y", "DE10Y", "FR10Y"):
        p_ans = PRIMARY / f"answers-closed-{OPUS}-num-{s_code}.jsonl"
        if r.sha(p_ans) != man["source_hashes"][f"primary/{p_ans.name}"]:
            raise SystemExit(f"Primary answers {p_ans.name} changed")

    d = json.loads((store / "daily4.json").read_text(encoding="utf-8"))
    T = json.loads((store / "truth.json").read_text(encoding="utf-8"))
    days = d["days"]
    y_map = {k: np.asarray(d[k], float) for k in enc.SERIES}

    pre = [b for b in T["blocks"] if b["period"] == "pre"]
    rec = [b for b in T["blocks"] if b["period"] == "recent"]
    bnd = r.CLOSED[OPUS][5]
    post = [b for b in rec if r.boundary_class(b["dates"], bnd) == "post"]
    idx_of = lambda bl: np.array([b["start"] for b in bl])[:, None] + np.arange(enc.L)[None, :]
    Ipre, Ipost = idx_of(pre), idx_of(post)

    rows = [json.loads(l) for l in ans_file.read_text(encoding="utf-8").splitlines()]
    check_ans = r.closed_answers(store, OPUS)
    orig_batches = r.BATCHES
    r.BATCHES = ("num-JP10Y", "num-US10Y", "num-DE10Y", "num-FR10Y")
    primary_ans = r.closed_answers(PRIMARY, OPUS)
    r.BATCHES = orig_batches

    A_of = lambda ans, bl, k: np.array([[ans.get(f"{dt_s}|{k}|num", np.nan) for dt_s in b["dates"]] for b in bl], float)
    Apre_chk = A_of(check_ans, pre, SERIES)
    Apost_chk = A_of(check_ans, post, SERIES)
    Apre_pri = A_of(primary_ans, pre, SERIES)
    Apost_pri = A_of(primary_ans, post, SERIES)

    # Score check_cell and rescored primary US10Y under fresh rng(SEED+2); note main table primary_cell_encompassing consumed JP10Y draws earlier in cmd_score
    c_chk = enc.score_cell(days, y_map[SERIES], Ipre, Apre_chk, Ipost, Apost_chk, np.random.default_rng(enc.SEED + 2))
    keep_chk = c_chk.pop("_keep_pre", None)
    c_chk.pop("_boot", None)

    c_pri = enc.score_cell(days, y_map[SERIES], Ipre, Apre_pri, Ipost, Apost_pri, np.random.default_rng(enc.SEED + 2))
    keep_pri = c_pri.pop("_keep_pre", None)
    c_pri.pop("_boot", None)

    # 100-seed & B=20,000 stability (identical seed generator to encompassing_rcrt.cmd_score)
    seed_rng = np.random.default_rng(20261144)
    SEEDS_100 = [int(s) for s in seed_rng.integers(1, 2**31 - 1, size=100)]
    Ik, Ak = Ipre[keep_chk], Apre_chk[keep_chk]
    dk = [[days[idx] for idx in row] for row in Ik]
    ok_mat = np.isfinite(Ak) & np.isfinite(y_map[SERIES][Ik])
    ym, ry, syy, _ = enc.precompute_encompassing(y_map[SERIES][Ik], Ik, dk, ok_mat)
    A0 = np.where(ok_mat, Ak, 0.0)
    am = A0.sum(1) / np.maximum(ok_mat.sum(1), 1)
    sya_t = {t: np.einsum("nl,nl->n", ry[t], A0) for t in ("Y", "M", "W")}

    valid_s = np.min(Ik, axis=1) - enc.SHIFT >= 0
    Is, As = Ik[valid_s] - enc.SHIFT, Ak[valid_s]
    ds = [[days[idx] for idx in row] for row in Is]
    ok_s = np.isfinite(As) & np.isfinite(y_map[SERIES][Is])
    _, ry_s, syy_s, _ = enc.precompute_encompassing(y_map[SERIES][Is], Is, ds, ok_s)
    sya_s = {t: np.einsum("nl,nl->n", ry_s[t], np.where(ok_s, As, 0.0)) for t in ("Y", "M", "W")}

    def eval_W(Ws: np.ndarray):
        w_sum = Ws.sum(1)
        my = (Ws @ ym) / w_sum
        ma = (Ws @ am) / w_sum
        syy0 = (Ws @ (ym ** 2)) / w_sum - my ** 2
        sya0 = (Ws @ (ym * am)) / w_sum - my * ma
        bt = {"level": np.where(syy0 > 1e-12, sya0 / syy0, np.nan)}
        for t in ("Y", "M", "W"):
            bt[t] = np.where((Ws @ syy[t]) > 1e-12, (Ws @ sya_t[t]) / (Ws @ syy[t]), np.nan)
        lab, _ = enc.gate_from_boot(bt)
        fake_flag = False
        tm = {"above_year": "Y", "above_monthly": "M", "above_weekly": "W"}.get(lab)
        if tm is not None:
            Wss = Ws if valid_s.all() else Ws[:, valid_s]
            den_s = Wss @ syy_s[tm]
            fake_flag = bool(enc.pct(np.where(den_s > 1e-12, (Wss @ sya_s[tm]) / den_s, np.nan), 2.5) > 0)
        return lab, fake_flag

    seed_labels, seed_fakes = {}, 0
    for s_val in SEEDS_100:
        lb, fk = eval_W(enc.boot_weights(np.random.default_rng(s_val), len(Ak), enc.B_MAIN))
        seed_labels[lb] = seed_labels.get(lb, 0) + 1
        seed_fakes += int(fk)
    lb20k, fk20k = eval_W(enc.boot_weights(np.random.default_rng(20261145), len(Ak), 20000))
    c_chk["seed_stability"] = {
        "n_seeds": len(SEEDS_100),
        "label_counts": seed_labels,
        "fake_flag_count": seed_fakes,
        "b20k_label": lb20k,
        "b20k_fake_flag": fk20k,
    }

    # Paired contrast: check - primary on common pre-boundary blocks
    rng_cmp = np.random.default_rng(enc.SEED + 10)
    both = keep_chk & keep_pri
    paired = {"n_common_blocks": int(both.sum())}
    if both.sum() >= 30:
        Ic = Ipre[both]
        dc = [[days[idx] for idx in row] for row in Ic]
        Wc = enc.boot_weights(rng_cmp, int(both.sum()), enc.B_MAIN)
        pa, ba, _, _ = enc.fit_encompassing_single(y_map[SERIES][Ic], Ic, dc, Apre_chk[both], Wc)
        pb, bb, _, _ = enc.fit_encompassing_single(y_map[SERIES][Ic], Ic, dc, Apre_pri[both], Wc)
        for t in enc.TIERS:
            df = ba[t] - bb[t]
            paired[t] = {"point": enc.clean_float(pa[t] - pb[t]), "ci": [enc.clean_float(enc.pct(df, 2.5)), enc.clean_float(enc.pct(df, 97.5))]}
    else:
        paired["undecidable"] = True

    # Country contrasts: check_US10Y - primary_{JP10Y, DE10Y, FR10Y}
    country_diffs = {}
    for other in ("JP10Y", "DE10Y", "FR10Y"):
        Ao = A_of(primary_ans, pre, other)
        ko = (np.isfinite(Ao) & np.isfinite(y_map[other][Ipre])).sum(1) >= 18
        both_c = keep_chk & ko
        entry = {"n_common_blocks": int(both_c.sum())}
        if both_c.sum() >= 30:
            Ic = Ipre[both_c]
            dc = [[days[idx] for idx in row] for row in Ic]
            Wc = enc.boot_weights(rng_cmp, int(both_c.sum()), enc.B_MAIN)
            p_us, b_us, _, _ = enc.fit_encompassing_single(y_map[SERIES][Ic], Ic, dc, Apre_chk[both_c], Wc)
            p_ot, b_ot, _, _ = enc.fit_encompassing_single(y_map[other][Ic], Ic, dc, Ao[both_c], Wc)
            for t in enc.TIERS:
                df = b_us[t] - b_ot[t]
                entry[t] = {"point": enc.clean_float(p_us[t] - p_ot[t]), "ci": [enc.clean_float(enc.pct(df, 2.5)), enc.clean_float(enc.pct(df, 97.5))]}
        else:
            entry["undecidable"] = True
        country_diffs[f"US10Y-{other}"] = entry

    window = json.loads((store / "window.json").read_text(encoding="utf-8"))
    main_res = json.loads((HERE.parent / "results/encompassing-main-20261114.json").read_text(encoding="utf-8"))
    opus_main = main_res["models"][OPUS]

    res = {
        "spec": man["spec"],
        "auxiliary": True,
        "post_hoc_sensitivity": True,
        "series": SERIES,
        "model": OPUS,
        "old_label": OLD_LABEL,
        "new_label": NEW_LABEL,
        "manifest_sha256": r.sha(MANIFEST),
        "encompassing_code_sha256": r.sha(HERE / "encompassing_rcrt.py"),
        "window": window,
        "scored_utc": dt.datetime.now(dt.UTC).isoformat(),
        "scored_within_window": dt.datetime.now(dt.UTC) < dt.datetime.fromisoformat(window["deadline_utc"]),
        "request_hash": ledger["request_hash"],
        "batch_id": ledger.get("batch"),
        "batch_final_status": ledger.get("final_status"),
        "usage": r.usage_of(store, OPUS, BATCH),
        "status_counts": {s: sum(x["status"] == s for x in rows) for s in sorted({x["status"] for x in rows})},
        "served_models": sorted({x["model"] for x in rows if x.get("model")}),
        "check_cell": c_chk,
        "primary_cell_encompassing": opus_main["series"][SERIES],
        "primary_cell_rescored": c_pri,
        "answers_all_75_blocks": answer_stats(np, T, primary_ans, check_ans, ("pre", "recent")),
        "answers_pre_60_blocks": answer_stats(np, T, primary_ans, check_ans, ("pre",)),
        "paired_check_minus_primary": paired,
        "check_country_differences": country_diffs,
        "primary_country_differences": opus_main["country_differences"],
    }
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    RESULT.write_text(json.dumps(clean(res), indent=1, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "status_counts": res["status_counts"],
        "usage": res["usage"],
        "check_label": c_chk["label"],
        "check_flags": c_chk["flags"],
        "check_tiers": c_chk["tiers"],
        "paired_check_minus_primary": paired,
    }, ensure_ascii=False, indent=1))


def main():
    cmd, *args = sys.argv[1:]
    if cmd == "prepare" and not args:
        return prepare()
    if cmd == "preflight" and not args:
        return preflight()
    if cmd == "declare" and not args:
        return declare()
    if cmd == "execute" and args == [BATCH]:
        return execute()
    if cmd == "score" and not args:
        return score()
    r, store = config()
    check(r)
    allowed = {"plan": [OPUS], "reserve": [OPUS, BATCH], "cancel": [OPUS, BATCH], "usage": [], "fetch": []}
    if allowed.get(cmd) != args:
        raise SystemExit(f"Unapproved command/args: {cmd} {args}")
    return getattr(r, cmd)(store, *args)


if __name__ == "__main__":
    main()
