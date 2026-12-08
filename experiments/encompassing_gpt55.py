"""Memory: the gpt-5.5-2026-04-23 row of the main table (ADR 0076 decision 4, PLAN method 5).

Runs encompassing_rcrt.py `score` unchanged on one model only and writes a separate result file. The 7-model result
(encompassing-main-20261114.json) and every 7-model post-hoc sensitivity are neither rerun nor rewritten.

  score [OUT]   score gpt-5.5-2026-04-23 from the primary store (default OUT: ../results/encompassing-gpt55-20261123.json)

Fixed before any gpt-5.5 answer is scored (rules are those of encompassing_rcrt.cmd_score):
- Same store, calendar, blocks, tiers, gate, bootstrap (B=2000 main, 100 seeds, B=20000), 250-observation control, recent
  pre/straddle/post groups by the stated boundary, country differences and the two-choice task.
- Model set: only gpt-5.5. The open-weight and the two other closed models are skipped, so the per-run generator
  rng = default_rng(SEED + 2) starts fresh for gpt-5.5 (in the 7-model run it was advanced by the models scored before;
  gpt-5.5 had no answers then and consumed nothing). The 100-seed and B=20000 weights depend only on the block count.
- Answers: those saved by resolution.py (the first valid answer per request across the first round and the format-only
  resends), read through frozen.closed_answers. Nothing is sent from here and no answer text is written to Git.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODEL = "gpt-5.5-2026-04-23"
MAIN_NAME = "encompassing-main-20261114.json"
DEFAULT_OUT = HERE.parent / "results/encompassing-gpt55-20261123.json"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load():
    spec = importlib.util.spec_from_file_location("encompassing_rcrt_gpt55", HERE / "encompassing_rcrt.py")
    enc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(enc)
    return enc


def score(out):
    out = Path(out)
    if out.exists():
        raise SystemExit(f"{out} exists; the scored row is kept, not rewritten")
    enc = load()
    if enc.frozen.CLOSED[MODEL][1] != {"reasoning": {"effort": "none"}} or enc.frozen.CLOSED[MODEL][2] != 128:
        raise SystemExit("gpt-5.5 settings differ from the 2026-11-12 amendment; not scored")
    enc.frozen.OPEN = {}
    enc.frozen.CLOSED = {MODEL: enc.frozen.CLOSED[MODEL]}
    captured = []
    real = enc.write_atomic

    def capture(path, obj):
        """cmd_score writes once, to the 7-model file name; the object is kept in memory and nothing is written there."""
        if Path(path).name != MAIN_NAME or captured:
            raise SystemExit(f"unexpected write {path}")
        captured.append(obj)

    enc.write_atomic = capture
    enc.cmd_score()
    if len(captured) != 1:
        raise SystemExit("cmd_score did not produce a result; nothing is saved")
    res = captured[0]
    if list(res["models"]) != [MODEL]:
        raise SystemExit(f"expected exactly {MODEL} in the result, got {list(res['models'])}; nothing is saved")
    res["row_of"] = {"model": MODEL, "main_result": MAIN_NAME, "wrapper": "encompassing_gpt55.py",
                     "wrapper_sha256": sha(__file__), "scoring_code_sha256": sha(HERE / "encompassing_rcrt.py"),
                     "resolution_code_sha256": sha(HERE / "resolution.py"),
                     "note": "acquired after the 7-model results and the method revision were seen; reasoning effort none"}
    real(out, res)
    print(json.dumps({"saved": str(out), "models": list(res["models"])}))


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "score" and len(sys.argv) <= 3:
        score(sys.argv[2] if len(sys.argv) == 3 else DEFAULT_OUT)
    else:
        raise SystemExit(__doc__)
