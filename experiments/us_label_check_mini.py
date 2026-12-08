"""Approved Confirmation A for GPT-5.4-mini; reuse fixed inputs and existing scoring.

prepare | declare | plan | reserve [retryN] | execute [retryN] | retry 1|2 | fetch | cancel [retryN] | usage | score
No primary-store writes, other models, or automatic new batches.
Format-invalid resends require a separate reservation; all batches share one window/cap.
"""
from __future__ import annotations

import datetime as dt
import json
import shutil
import sys
import time
from pathlib import Path

import us_label_check as base

HERE = Path(__file__).resolve().parent
MODEL = "gpt-5.4-mini-2026-03-17"
STORE = base.BASE / "memory-us-label-check-mini-20261115"
MANIFEST = HERE / "us-label-check-mini-manifest-20261115.json"
CAP_USD = 2.20


def config():
    r = base._load("resolution_mini_label", HERE / "resolution.py")
    r.CANON, r.MANIFEST = STORE, MANIFEST
    r.SERIES = {base.SERIES: ("YIELD_US_10Y", base.NEW_LABEL)}
    r.CLOSED = {MODEL: r.CLOSED[MODEL]}
    r.BATCHES, r.AB_SERIES, r.OPEN = (base.BATCH,), (), {}
    r.CAP_USD = {"openai": CAP_USD}
    return r, STORE


def check(r):
    man = r.check_fixed(STORE)
    for name, key in (("resolution.py", "analysis_code_sha256"),
                      ("us_label_check.py", "shared_adapter_code_sha256"),
                      ("us_label_check_mini.py", "adapter_code_sha256"),
                      ("encompassing_rcrt.py", "encompassing_code_sha256")):
        if r.sha(HERE / name) != man[key]:
            raise SystemExit(f"Code hash mismatch: {name}")
    rows = list(r.requests_of(STORE, MODEL, base.BATCH))
    fixed = man["cost_bound_usd"][MODEL][base.BATCH]
    if (len(rows) != 1575 or r.request_hash(MODEL, rows) != fixed["request_hash"]
            or r.bound(MODEL, rows) != {k: v for k, v in fixed.items() if k != "request_hash"}):
        raise SystemExit("Request settings or bound differ from fixed manifest")
    return man


def prepare():
    r, store = config()
    if store.exists() or MANIFEST.exists():
        raise SystemExit("Prepared input exists; never overwrite or redraw")
    # Derive the one approved label replacement from the unchanged primary prompts.
    rows = []
    for line in (base.PRIMARY / "prompts-closed.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["id"].endswith("|US10Y|num"):
            day = row["id"].split("|")[0]
            if row["prompt"] != r.Q_CLOSED.format(label=base.OLD_LABEL, d=day):
                raise SystemExit("Unexpected primary prompt")
            rows.append({"id": row["id"], "prompt": r.Q_CLOSED.format(label=base.NEW_LABEL, d=day)})
    if len(rows) != 1575 or len({x["id"] for x in rows}) != 1575:
        raise SystemExit("Expected 1575 distinct US numeric prompts")
    estimate = r.bound(MODEL, rows)
    if estimate["max_usd"] > CAP_USD:
        raise SystemExit("Prepared batch exceeds approved cap")
    sources = {"primary/" + name: r.sha(base.PRIMARY / name)
               for name in ("daily4.json", "truth.json", "prompts-closed.jsonl")}
    for series in ("JP10Y", "US10Y", "DE10Y", "FR10Y"):
        name = f"answers-closed-{MODEL}-num-{series}.jsonl"
        sources["primary/" + name] = r.sha(base.PRIMARY / name)
    store.mkdir()
    for name in ("daily4.json", "truth.json"):
        shutil.copyfile(base.PRIMARY / name, store / name)
        if r.sha(store / name) != sources["primary/" + name]:
            raise SystemExit("Primary copy hash mismatch")
    base.write_once(store / "prompts-closed.jsonl", "".join(json.dumps(x) + "\n" for x in rows))
    base.write_once(store / "prompts-open.jsonl", "")
    man = {"spec": "prompt-checks-plan-20261113.md", "model": MODEL,
           "series": "US10Y", "new_label": base.NEW_LABEL, "n_per_model": 1575,
           "window_hours": 2, "resend_rounds": 2, "source_hashes": sources,
           "closed_send_approved": {"openai": True, "anthropic": False},
           "cap_usd": r.CAP_USD,
           "primary_manifest_sha256": r.sha(HERE / "resolution-manifest.json"),
           "analysis_code_sha256": r.sha(HERE / "resolution.py"),
           "shared_adapter_code_sha256": r.sha(HERE / "us_label_check.py"),
           "adapter_code_sha256": r.sha(__file__),
           "encompassing_code_sha256": r.sha(HERE / "encompassing_rcrt.py"),
           "cost_bound_usd": {MODEL: {base.BATCH: dict(estimate, request_hash=r.request_hash(MODEL, rows))}}}
    for name, key in (("daily4.json", "daily4_sha256"), ("truth.json", "truth_sha256"),
                      ("prompts-open.jsonl", "prompts_open_sha256"),
                      ("prompts-closed.jsonl", "prompts_closed_sha256")):
        man[key] = r.sha(store / name)
    base.write_once(MANIFEST, json.dumps(man, indent=2) + "\n")
    check(r)
    print(json.dumps(man))


def execute(batch):
    import openai

    r, store = config()
    check(r)
    end = base.deadline(store)
    cancel_at = end - dt.timedelta(minutes=10)
    now = lambda: dt.datetime.now(dt.UTC)
    if now() >= end - dt.timedelta(minutes=20):
        raise SystemExit("New-send deadline reached")
    original_client = openai.OpenAI
    openai.OpenAI = lambda *args, **kwargs: original_client(*args, timeout=30, max_retries=0, **kwargs)
    # Existing submit binds the reservation, enforces one batch and cumulative cap,
    # and records an attempt before upload: interruptions must not be blindly resent.
    base.bounded(120, lambda: r.submit(store, MODEL, batch))
    key = f"{MODEL}:{batch}"
    while now() < end:
        ledger = json.loads((store / "batches.json").read_text())[key]
        if "final_status" in ledger:
            print("BATCH_FINAL", json.dumps(ledger), "USAGE", json.dumps(r.usage_of(store, MODEL, batch)))
            return
        if now() >= cancel_at and not ledger.get("cancel_requested_utc"):
            try:
                base.bounded(min(60, (end - now()).total_seconds()), lambda: r.cancel(store, MODEL, batch))
            except Exception as exc:
                # A terminal/cancelling race or network error must not stop recovery.
                print("CANCEL_RETRY", type(exc).__name__, flush=True)
        try:
            base.bounded(min(60, (end - now()).total_seconds()), lambda: r.fetch(store))
        except Exception as exc:
            print("FETCH_RETRY_READ_ONLY", type(exc).__name__, flush=True)
        time.sleep(max(0, min(20, (end - now()).total_seconds())))
    ledger = json.loads((store / "batches.json").read_text())[key]
    if "final_status" in ledger:
        print("BATCH_FINAL", json.dumps(ledger), "USAGE", json.dumps(r.usage_of(store, MODEL, batch)))
        return
    raise SystemExit("Deadline reached; preserve reservation until terminal settlement")


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    command, *extra = sys.argv[1:]
    if command == "prepare" and not extra:
        return prepare()
    r, store = config()
    check(r)
    # Reuse the existing paired/bootstrap/country-comparison implementation.
    base.OPUS, base.STORE, base.MANIFEST = MODEL, STORE, MANIFEST
    base.RESULT = HERE.parent / "results/us-label-check-mini-20261115.json"
    base.config, base.check = config, check
    if command in ("declare", "score") and not extra:
        return getattr(base, command)()
    if command == "retry" and extra in (["1"], ["2"]):
        return r.retry(store, MODEL, extra[0])
    if command in ("reserve", "execute", "cancel"):
        batch = extra[0] if len(extra) == 1 else base.BATCH
        if len(extra) > 1 or batch not in (base.BATCH, "retry1", "retry2"):
            raise SystemExit("Unsupported batch")
        if command == "execute":
            return execute(batch)
        return getattr(r, command)(store, MODEL, batch)
    args = {"plan": (MODEL,), "fetch": (), "usage": ()}
    if command not in args or extra:
        raise SystemExit("Unsupported command")
    return getattr(r, command)(store, *args[command])


if __name__ == "__main__":
    main()
