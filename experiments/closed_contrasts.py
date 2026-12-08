"""Post-hoc simultaneous bands for the nine closed-model above-weekly contrasts."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

import critical_review as review

enc = review.enc
RESULTS = Path(__file__).resolve().parents[1] / "results"
SEED = 20261203
REPS = 5000


def run():
    enc.frozen.check_fixed(enc.CANON)
    daily = json.loads((enc.CANON / "daily4.json").read_text())
    truth = json.loads((enc.CANON / "truth.json").read_text())
    blocks = [b for b in truth["blocks"] if b["period"] == "pre"]
    starts = np.array([b["start"] for b in blocks])
    assert len(starts) == 60 and np.all(np.diff(starts) >= enc.L)
    indices = starts[:, None] + np.arange(enc.L)
    stats, answer_hashes, sources = {}, {}, {}
    for name in ("encompassing-main-20261114.json", "encompassing-gpt55-20261123.json"):
        archive = json.loads((RESULTS / name).read_text())
        sources[name] = enc.sha(RESULTS / name)
        for model, record in archive["models"].items():
            if record["kind"] != "closed":
                continue
            answers = enc.frozen.closed_answers(enc.CANON, model)
            stats[model] = {}
            for country in enc.SERIES:
                matrix = np.array([[answers[f"{day}|{country}|num"] for day in b["dates"]] for b in blocks])
                assert np.isfinite(matrix).all() and matrix.shape == (60, enc.L)
                cell = review.sufficient(np.array(daily[country]), indices, daily["days"], matrix)
                saved = record["series"][country]["tiers"]["W"]["point"]
                stats[model][country] = (cell, saved)
                answer_hashes[f"{model}|{country}"] = hashlib.sha256(matrix.tobytes()).hexdigest()
    assert len(stats) == 3
    rng = np.random.default_rng(SEED)
    inference = {}
    for scheme, span in (("iid", 1), ("moving3", 3), ("moving6", 6), ("year", 1)):
        years = [b["dates"][0][:4] for b in blocks] if scheme == "year" else None
        weights = review.weights(rng, len(blocks), REPS, span, years)
        points, draws = {}, []
        for model, cells in stats.items():
            fits = {}
            for country, (cell, saved) in cells.items():
                point, boot = review.fit_stats(cell, weights)
                np.testing.assert_allclose(point[-1], saved, atol=1e-8, rtol=0)
                fits[country] = boot[:, -1]
            for country in ("JP10Y", "DE10Y", "FR10Y"):
                points[f"{model}|US-{country}"] = cells["US10Y"][1] - cells[country][1]
                draws.append(fits["US10Y"] - fits[country])
        q, lower, upper = review.simultaneous(np.array(list(points.values())), np.column_stack(draws))
        inference[scheme] = {"contrast_max_statistic_95": q, "contrasts": {
            key: {"point": value, "simultaneous_ci": [lo, hi]}
            for (key, value), lo, hi in zip(points.items(), lower, upper, strict=True)}}
    return {"seed": SEED, "resamples": REPS, "blocks": len(blocks), "numpy": np.__version__,
            "aggregate_sha256": sources, "answer_matrix_sha256": answer_hashes,
            "input_sha256": {n: enc.sha(enc.CANON / n) for n in ("daily4.json", "truth.json")},
            "code_sha256": {p.name: enc.sha(p) for p in map(Path, (
                __file__, review.__file__, enc.__file__, enc.frozen.__file__))}, "inference": inference}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = json.dumps(run(), indent=1, allow_nan=False)
    with args.output.open("x") as f:
        f.write(payload + "\n")
