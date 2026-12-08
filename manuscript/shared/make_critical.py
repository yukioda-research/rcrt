"""Generate all critical-review displays directly from the post-hoc result archive."""
from pathlib import Path
import json
from statistics import NormalDist
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))  # Build runs Python in isolated mode.
import tablefmt  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "tables"
RESULT = HERE.parents[1] / "results/critical-review-20261115-checked.json"


def number(x):
    return tablefmt.unsigned_zero(f"{x:.3f}").replace("-", "$-$")


def interval(v):
    return f"[{number(v[0])}, {number(v[1])}]"


def table(name, caption, label, columns, header, rows, small=r"\tabseven", place="!htb"):
    text = [r"\begin{table*}[" + place + r"]\centering" + small, r"\caption{" + caption + r"}\label{" + label + "}",
            *tablefmt.block(header, rows, columns), r"\end{table*}"]
    (OUT / name).write_text("\n".join(text) + "\n")


def main():
    OUT.mkdir(exist_ok=True)
    r = json.loads(RESULT.read_text())
    primary = json.loads((RESULT.parent / "encompassing-main-20261114.json").read_text())
    robust = json.loads((RESULT.parent / "encompassing-robustness-20261114.json").read_text())
    open_counts = [c["label"] != "none" for m in primary["models"].values() if m["kind"] == "open" for c in m["series"].values()]
    changed = sum(c["label"] != primary["models"][m]["series"][k]["label"]
                  for m, cs in robust["japanese_prompts"].items() if primary["models"][m]["kind"] == "open" for k, c in cs.items())
    names = {"weekly_linear": "Week-end linear", "weekly_quadratic": "Week-end quadratic time",
             "weekly_state": "Week-end state switch", "weekly_lag5": "Week-end, lag 5 obs.",
             "weekly_hermite": "Week-end shape-preserving cubic", "monthly_state": "Month-end state switch"}
    rows = []
    full_rows = []
    for name, title in names.items():
        maxima = [max(r["nulls"][f"{k}|{name}|noise{noise}"]["overclassification"]["rate"] for k in ("JP10Y", "US10Y", "DE10Y", "FR10Y")) for noise in (2, 8)]
        det = [k[:2] for k in ("JP10Y", "US10Y", "DE10Y", "FR10Y") if r["nulls"][f"{k}|{name}|noise0"]["overclassification"]["count"]]
        rows.append([title, "above M" if name == "monthly_state" else "W", *[f"{v*100:.1f}\\%" for v in maxima], ", ".join(det) or "none"])
        for k in ("JP10Y", "US10Y", "DE10Y", "FR10Y"):
            for noise in (2, 8):
                v = r["nulls"][f"{k}|{name}|noise{noise}"]
                cell = v["overclassification"]
                full_rows.append([title, k[:2], str(noise), f"{cell['rate']*100:.1f}", "[" + ", ".join(f"{x*100:.1f}" for x in cell["wilson95"]) + "]", f"{v['single_W']['rate']*100:.1f}"])
    table("critical_nulls.tex", "Coarse-responder stress checks on the fixed 60 primary blocks. Each responder uses only weekly or monthly anchors, including state selection and derivatives. Columns show maximum over-classification across countries at 2/8 bp Gaussian noise (500 replicates, 1,000 bootstrap draws); the final column lists deterministic noise-free detections, each evaluated once. These are conditional fixed-design stress checks, not a re-estimation of the original random-block calibration.", "tab:critical_nulls", "llrrl", ["Responder", "Over-classification", "2 bp max", "8 bp max", "0 bp detection"], rows)
    table("critical_nulls_full.tex", "Complete noisy stress checks (500 replicates per cell); rates and Wilson intervals are percentages. Single W omits sequential gates; the over-classification column uses W for weekly responders and above M for the monthly responder.", "tab:critical_nulls_full", "llrrrr", ["Responder", "Country", "Noise bp", "Over-class.", "Wilson 95\\%", "Single W"], full_rows,
          place="!htb")  # may follow its paragraph on the same page
    rows = []
    contrast_data = json.loads((RESULT.parent / "closed-contrasts-20261203.json").read_text())["inference"]
    # profile bands from the post-hoc eight-model run (128 coefficients; the seven-model family of 112 on the same draws is kept in the archive)
    sens = json.loads((RESULT.parent / "gpt55-sensitivity-20261206.json").read_text())
    band = sens["A_simultaneous_bands"]
    schemes = (("iid", "Independent blocks"), ("moving3", "Moving blocks, length 3"), ("moving6", "Moving blocks, length 6"), ("year", "Start-year clusters"))
    assert band["scheme_order"] == [k for k, _ in schemes] and band["families"]["128"].startswith("8 models")
    closed = (("claude-opus-4-5-20251101", "Opus"), ("gpt-5.4-mini-2026-03-17", "Mini"), ("gpt-5.5-2026-04-23", "GPT-5.5"))
    for scheme, title in schemes:
        s = band["schemes"][scheme]
        for model, short in closed:
            c = s["cells"][f"{model}|US10Y"]
            # prose: every closed-model U.S. cell keeps W in all schemes, in the 128 family and (for the seven-model cells) in the 112 family
            assert c["all_four_lower_positive_128"] and all(t["simultaneous_ci_128"][0] > 0 for t in c["tiers"].values())
            if short != "GPT-5.5":
                assert c["all_four_lower_positive_112"] and all(t["simultaneous_ci_112"][0] > 0 for t in c["tiers"].values())
            rows.append([title, short, interval(c["tiers"]["W"]["simultaneous_ci_128"]), "W" if c["all_four_lower_positive_128"] else "not W"])
    table("critical_inference.tex", f"Post-hoc simultaneous bootstrap sensitivity ({sens['resamples']:,} resamples per scheme). Bands use the 95th percentile of the maximum absolute standardized deviation across all 128 profile coefficients of the eight models; W requires positive simultaneous lower bounds at all four gates. Moving blocks group adjacent sampled blocks in temporal order; year clusters use block start years. These model-dependent sensitivity bands do not confer distribution-free coverage or repair the undercoverage of the primary bootstrap intervals.", "tab:critical_inference", "llll", ["Resampling", "Model", r"Simultaneous $\beta_{\perp W}$ band", "All gates"], rows)
    contrast_rows = []
    for model, short in (("claude-opus-4-5-20251101", "Opus"), ("gpt-5.4-mini-2026-03-17", "Mini"),
                         ("gpt-5.5-2026-04-23", "GPT-5.5")):
        for country in ("JP", "DE", "FR"):
            key = f"{model}|US-{country}10Y"
            bands = [contrast_data[s]["contrasts"][key]["simultaneous_ci"] for s in ("iid", "moving3", "moving6", "year")]
            # The results paragraph reports this exception across all four schemes.
            for lo, hi in bands:
                assert hi > 0 and (lo <= 0) == (short == "Mini" and country == "FR")
            contrast_rows.append([short, "US--" + country, *map(interval, bands)])
    table("critical_contrasts.tex", "Post-hoc simultaneous 95\\% sensitivity bands across the nine closed-model U.S.-minus-other above-weekly slopes. All contrasts use the same 5,000 draws per scheme from the 60 primary blocks. Moving groups contain three or six consecutive sampled blocks in circular order; year clusters use block start years.", "tab:critical_contrasts", "llllll", ["Model", "Contrast", "Independent", "Moving 3", "Moving 6", "Year"], contrast_rows)
    const = [v[t]["target_only"]["rate"] for key, v in r["post_controls"].items() if "|constant|" in key for t in ("Y", "M", "W")]
    assert len(const) == 24
    post_lo, post_hi = f"{100*min(const):.1f}\\%", f"{100*max(const):.1f}\\%"
    rows = []
    for k in ("JP10Y", "US10Y", "DE10Y", "FR10Y"):
        for profile, title in (("constant", "Constant"), ("weekly", "Week-end interpolation"), ("positive_level|1", "Daily, aligned levels"), ("inverted_level|1", "Daily, inverted levels")):
            for noise in (2, 8):
                v = r["post_controls"][f"{k}|{profile}|noise{noise}"]["W"]
                rows.append([k[:2], title, str(noise), f"{100*v['target_only']['rate']:.1f}", f"{100*v['level_and_target']['rate']:.1f}"])
    table("critical_post.tex", "Target-W warning rates on the same ten closed-model post-boundary blocks (500 replicates, percentages). The primary target-only rule and the level-and-target sensitivity rule are evaluated directly; across the Y, M, and W tiers, the target-only rule warns for constant responses in " + post_lo + "--" + post_hi + " of replicates per test. Full lambda grids, all tiers, and Wilson intervals are in the code repository. Inverted levels retain exact within-block daily movements while reversing block-level means.", "tab:critical_post", "llrrr", ["Country", "Responder", "Noise bp", "Target only", "Level + target"], rows)
    macros = {"critPostNullMin": post_lo, "critPostNullMax": post_hi, "critOpenDetected": str(sum(open_counts)), "critOpenND": str(len(open_counts)-sum(open_counts)), "critJAChanges": str(changed)}
    ja = robust["japanese_prompts"]["claude-opus-4-5-20251101"]["US10Y"]["ja_minus_en"]["W"]
    # Used in math mode: keep the space before the interval and after its comma visible.
    macros["critJADifference"] = number(ja["point"]) + r"\ [" + number(ja["ci"][0]) + r",\ " + number(ja["ci"][1]) + "]"
    countries = ("JP10Y", "US10Y", "DE10Y", "FR10Y")
    over = lambda name: max(r["nulls"][f"{k}|{name}|noise{noise}"]["overclassification"]["rate"] for k in countries for noise in (2, 8))  # noqa: E731
    macros["critOutsideWMax"] = f"{100*max(over(name) for name in names if name != 'monthly_state'):.1f}\\%"
    macros["critOutsideMMax"] = f"{100*over('monthly_state'):.1f}\\%"
    # Width of the simultaneous bands relative to a pointwise normal interval (critical value over z(0.975)).
    z = NormalDist().inv_cdf(.975)
    prof = [s["profile_max_statistic_95"] / z for s in r["inference"].values()]
    cont = [s["contrast_max_statistic_95"] / z for s in contrast_data.values()]
    macros["critWidenProfile"] = f"{min(prof):.1f}--{max(prof):.1f}"
    macros["critWidenContrast"] = f"{min(cont):.2f}--{max(cont):.2f}"
    macros["critWidenContrastMin"], macros["critWidenProfileMax"] = f"{min(cont):.2f}", f"{max(prof):.1f}"
    mini_lo = [s["cells"]["gpt-5.4-mini-2026-03-17|US10Y"]["tiers"]["W"]["simultaneous_ci"][0] for s in r["inference"].values()]
    macros["critMiniUSSimLoMin"], macros["critMiniUSSimLoMax"] = number(min(mini_lo)), number(max(mini_lo))
    (OUT / "critical_macros.tex").write_text("\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items()) + "\n")


if __name__ == "__main__":
    main()
