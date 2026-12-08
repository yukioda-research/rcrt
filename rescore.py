"""Re-score the saved model answers on a reference retrieved by the reader, and compare with results/.

  python rescore.py --reference DIR/daily4.json --output NEW_DIR [--steps score,gpt55,critical,revision]

The reference is first compared with the value digests of the fixed inputs (experiments/reference_fetch.py);
nothing is scored if it differs. The answers, sampled dates and prompts come from inputs/. Each step runs the
unmodified scoring code on a staged copy of the answer store and writes a new JSON under NEW_DIR/results, then
reports every value that differs from the shipped aggregate (numbers beyond a 1e-9 tolerance). File hashes, run
times, revision identifiers, the provenance block of the reference file and the two checks against the open-weight
run records are not compared: the staged reference file is not byte-identical to the original, which also
recorded local provenance.
"""
import argparse
import importlib.util
import json
import math
import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PRIMARY = "jgb-rate-memory-resolution-20261110"
GPT55 = "gpt-5.5-2026-04-23"
# Fields that are not results: run times, revision identifiers, provenance of the staged reference file, and the two
# checks against the open-weight run records, which are not part of the package. Every other field is compared.
SKIP = {"elapsed_s", "timing_s", "commit", "dirty", "daily4_meta", "meta", "row_of",
        "run_prompts_sha256_matches", "run_revision_matches"}


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def differences(a, b, path="", tol=1e-9):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k in SKIP or k.endswith("_sha256") or (k == "numpy" and path == ""):
                continue
            if k not in a or k not in b:
                yield f"{path}/{k}: present on one side only"
            else:
                yield from differences(a[k], b[k], f"{path}/{k}", tol)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            yield f"{path}: lengths {len(a)} and {len(b)}"
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                yield from differences(x, y, f"{path}[{i}]", tol)
    elif isinstance(a, bool) or isinstance(b, bool) or not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
        if a != b:
            yield f"{path}: {a!r} != {b!r}"
    elif not (math.isclose(a, b, rel_tol=tol, abs_tol=tol) or (math.isnan(a) and math.isnan(b))):
        yield f"{path}: {a!r} != {b!r}"


def stage(home, reference, with_gpt55):
    """Lay out the answer stores where the scoring code looks for them, under a private HOME."""
    base = home / ".local/share/academic-research"
    for store in sorted((HERE / "inputs").iterdir()):
        target = base / store.name
        target.mkdir(parents=True)
        for f in store.iterdir():
            if with_gpt55 or GPT55 not in f.name:
                shutil.copy(f, target / f.name)
        shutil.copy(reference, target / "daily4.json")
    return base / PRIMARY


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--reference", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--steps", default="score,gpt55")
    a = p.parse_args()
    steps = a.steps.split(",")
    if set(steps) - {"score", "gpt55", "critical", "revision", "contrasts"}:
        p.error("steps are score, gpt55, critical, revision and contrasts")
    if a.output.exists():
        p.error("output directory must be new")
    if not (HERE / "inputs" / PRIMARY).is_dir():
        p.error("this package was prepared without inputs/; the answers are needed for re-scoring")
    fetch = load("reference_fetch", HERE / "experiments/reference_fetch.py")
    if not fetch.verify(json.loads(a.reference.read_text())):
        raise SystemExit(1)
    out = a.output.resolve(); (out / "results").mkdir(parents=True)
    failed = False
    for step in steps:
        # Every seven-model result was computed before the gpt-5.5 answers existed; the random stream depends on that.
        home = out / f"home-{step}"
        canon = stage(home, a.reference, with_gpt55=step in ("gpt55", "contrasts"))
        os.environ["HOME"] = str(home)
        for name in [n for n in sys.modules if n in ("enc", "frozen", "critical_review") or n.startswith("step_")]:
            del sys.modules[name]
        name, saved = {"score": ("encompassing_rcrt.py", "encompassing-main-20261114.json"),
                       "gpt55": ("encompassing_gpt55.py", "encompassing-gpt55-20261123.json"),
                       "contrasts": ("closed_contrasts.py", "closed-contrasts-20261203.json"),
                       "critical": ("critical_review.py", "critical-review-20261115-checked.json"),
                       "revision": ("revision_analyses.py", "revision-20261116-checked.json")}[step]
        if step == "contrasts":
            sys.modules["critical_review"] = load("critical_review", HERE / "experiments/critical_review.py")
        mod = load("step_" + step, HERE / "experiments" / name)
        enc = mod if step == "score" else (mod.load() if step == "gpt55" else mod.enc)
        assert enc.CANON == canon, (enc.CANON, canon)
        manifest = json.loads(enc.frozen.MANIFEST.read_text())

        def check_fixed(store, manifest=manifest, enc=enc):
            """Sampled dates and prompts by SHA-256 as in the paper; the reference by value digest (verified above)."""
            for fname, key in (("prompts-closed.jsonl", "prompts_closed_sha256"), ("prompts-open.jsonl", "prompts_open_sha256"), ("truth.json", "truth_sha256")):
                if enc.frozen.sha(Path(store) / fname) != manifest[key]:
                    raise SystemExit(f"{fname} differs from the manifest; nothing is scored")
            return manifest
        enc.frozen.check_fixed = check_fixed
        enc.RES_DIR = out / "results"
        target = out / "results" / saved
        if step == "score":
            enc.cmd_score()
        elif step == "gpt55":
            mod.load = lambda enc=enc: enc
            mod.score(target)
        elif step == "contrasts":
            target.write_text(json.dumps(mod.run(), indent=1, allow_nan=False) + "\n")
        else:
            mod.subprocess.check_output = lambda *args, **kw: "not-a-repository\n"
            if step == "critical":
                result = mod.run(500, 1000, 5000)
            else:
                result = mod.run("coarse,anchor,real,ablation".split(","), 500, 1000, lambda m: print(m, flush=True))
            target.write_text(json.dumps(result, indent=1, allow_nan=False) + "\n")
        diffs = list(differences(json.loads(target.read_text()), json.loads((HERE / "results" / saved).read_text())))
        failed |= bool(diffs)
        print(f"{step}: {saved}: " + ("every compared number matches" if not diffs else f"{len(diffs)} differences"))
        for d in diffs:
            print("  ", d)
        shutil.rmtree(home)
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
