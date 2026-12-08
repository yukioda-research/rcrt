"""Generate the displays of the later-acquired GPT-5.5 row (#169) from its result archive only."""
from pathlib import Path
import json
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from control_warnings import control_warnings  # noqa: E402
import tablefmt  # noqa: E402

OUT = HERE / "tables"
RESULT = HERE.parents[1] / "results" / "encompassing-gpt55-20261123.json"
SENS = HERE.parents[1] / "results" / "gpt55-sensitivity-20261206.json"   # post-hoc offline sensitivity analyses of this model
MODEL = "gpt-5.5-2026-04-23"
COUNTRIES = (("US10Y", "U.S.", "US"), ("JP10Y", "Japan", "JP"), ("DE10Y", "Germany", "DE"), ("FR10Y", "France", "FR"))
LABEL = {"above_weekly": "W", "above_monthly": "M", "above_year": "Y", "none": "ND"}
TIERS = ("level", "Y", "M", "W")


def f2(x):
    return tablefmt.unsigned_zero(f"{x:.2f}").replace("-", "$-$")


def ci(v):
    return f"[{f2(v[0])}, {f2(v[1])}]"


def est(v):
    return f"{f2(v['point'])} {ci(v['ci'])}"


def main():
    OUT.mkdir(exist_ok=True)
    r = json.loads(RESULT.read_text()); g = r["models"][MODEL]; cells = g["series"]
    # the prose is written for this state of the archive; fail loudly if it changes
    assert r["row_of"]["model"] == MODEL and g["answers"]["n_valid"] == 7380 and g["served_models"] == [MODEL]
    # 7,380 = 6,300 numerical answers (60 pre-boundary + 15 recent blocks, 21 dates, four series) + 1,080 auxiliary two-choice answers
    n_recent = sum(g["recent_blocks"].values())
    n_numeric = (60 + n_recent) * 21 * len(COUNTRIES)
    assert n_recent == 15 and n_numeric == 6300 and all(cells[k]["n_missing_answers"] == 0 for k, _, _ in COUNTRIES)
    lab = {k: LABEL[cells[k]["label"]] for k, _, _ in COUNTRIES}
    assert lab == {"US10Y": "W", "JP10Y": "M", "DE10Y": "W", "FR10Y": "M"}, "prose: W in the U.S. and Germany, M in Japan and France"
    warn = {k: control_warnings(cells[k]) for k, _, _ in COUNTRIES}
    assert not any(w["shifted_date"] for w in warn.values())
    assert {k for k, w in warn.items() if w["post_target_only"]} == {"DE10Y"}, "prose: the German cell alone carries a post-boundary warning"
    assert all(cells[k]["seed_stability"]["label_counts"] == {cells[k]["label"]: 100} and cells[k]["seed_stability"]["b20k_label"] == cells[k]["label"]
               for k, _, _ in COUNTRIES), "prose: labels are the same in 100 seeds and at B = 20,000"
    cd = g["country_differences"]

    def us_minus(other):
        if f"US10Y-{other}" in cd:
            return cd[f"US10Y-{other}"]["W"]
        v = cd[f"{other}-US10Y"]["W"]
        return {"point": -v["point"], "ci": [-v["ci"][1], -v["ci"][0]]}
    diffs = {k: us_minus(k) for k in ("JP10Y", "DE10Y", "FR10Y")}
    assert all(d["ci"][0] > 0 for d in diffs.values()), "prose: every U.S.-minus-other weekly contrast is positive"

    rows = []
    for k, name, _ in COUNTRIES:
        c = cells[k]; post = c["control_post_boundary"]; fake = c["control_fake_date"]
        rows.append([name, f"\\textbf{{{lab[k]}}}" + (r"$^\dagger$" if warn[k]["post_target_only"] else ""), f"{c['mae_bp_median']:.1f}", f"{c['mae_bp_mean']:.1f}",
                     *[est(c["tiers"][t]) for t in TIERS], est(fake), est(post[post["tier"]]), "--" if k == "US10Y" else "+" + est(diffs[k])])
    text = [r"\begin{table*}[!htbp]\centering\tabseven",
            r"\caption{GPT-5.5 (\texttt{gpt-5.5-2026-04-23}, no reasoning, 128 output tokens), "
            f"scored by the same rule on the same 60 blocks; all {n_numeric:,} numerical answers, including those for the {n_recent} recent blocks, are format-valid. "
            r"Slopes with marginal 95\% whole-block bootstrap intervals. "
            r"Shift-250 and Post: selected-tier slope in the 250-observation shifted-date control and in the seven post-boundary blocks. "
            r"$^\dagger$: post-boundary warning under the primary rule. Last column: paired U.S.-minus-country contrast of $\beta_{\perp W}$. "
            r"Labels are identical in 100 bootstrap seeds and at $B = 20{,}000$. This model is included in the paired country contrasts "
            r"(Tables~\ref{tab:contrast_main} and~\ref{tab:critical_contrasts}) and post hoc in the offline sensitivity analyses (Tables~\ref{tab:robust_summary}, "
            r"\ref{tab:rev_coarse}, \ref{tab:rev_ablation_real}, \ref{tab:rev_rhokappa}, \ref{tab:critical_inference}, \ref{tab:wt1010}, \ref{tab:subperiod_profiles}, "
            r"and~\ref{tab:trimmed_profiles}) but not in the replication or the prompt and repeated-generation checks, which require new queries.}\label{tab:gpt55}",
            ]
    # two stacked panels (profile; controls and contrast) to stay legible in the narrow text block
    header = ["Series", "Label", "MedAE", "MeanAE", r"$\beta_{\mathrm{level}}$", r"$\beta_{\perp Y}$", r"$\beta_{\perp M}$", r"$\beta_{\perp W}$",
              r"Shift-250 $\beta_{\perp T^*}$", r"Post $\beta_{\perp T^*}$", r"U.S.\ minus $\Delta\beta_{\perp W}$"]
    text += tablefmt.block(header, rows, "lllllllllll", [[0, 1, 2, 3, 4, 5, 6, 7], [0, 1, 8, 9, 10]],
                           narrow_groups=[[0, 1, 2, 3, 4, 5], [0, 1, 6, 7, 8], [0, 1, 9, 10]]) + [r"\end{table*}"]
    (OUT / "gpt55.tex").write_text("\n".join(text) + "\n")

    m = {}
    for k, _, tag in COUNTRIES:
        w = cells[k]["tiers"]["W"]
        m[f"gptf{tag}W"], m[f"gptf{tag}WCI"], m[f"gptf{tag}MAE"] = f2(w["point"]), ci(w["ci"]), f"{cells[k]['mae_bp_median']:.1f}"
    m["gptfUSWLo"] = f2(cells["US10Y"]["tiers"]["W"]["ci"][0])
    assert cells["US10Y"]["tiers"]["W"]["ci"][0] > 0.5
    for k, tag in (("JP10Y", "JP"), ("DE10Y", "DE"), ("FR10Y", "FR")):
        m[f"gptfDiffUS{tag}"] = est(diffs[k])
        assert diffs[k]["ci"][0] > 0, "the main-text contrast table prints these contrasts with a plus sign"
    post = cells["DE10Y"]["control_post_boundary"]
    m["gptfDEPost"] = est(post[post["tier"]]); m["gptfPostBlocks"] = str(post["n_valid_blocks"])
    m.update(sensitivity_macros(cells))
    (OUT / "gpt55_macros.tex").write_text("\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in m.items()) + "\n")


def sensitivity_macros(cells):
    """Macros of the post-hoc offline sensitivity analyses (SENS); the assertions state what the prose built on them reads."""
    s = json.loads(SENS.read_text())
    assert s["model"] == MODEL and s["post_hoc"]
    m = {}
    sub = s["B_subperiod_and_trimmed"]["series"]
    lo = lambda v: v["ci"][0]
    for k, tag in (("US10Y", "US"), ("JP10Y", "JP")):
        a, b = sub[k]["2011-2016"]["tiers"]["W"], sub[k]["2017-2022"]["tiers"]["W"]
        m[f"gptf{tag}SubA"], m[f"gptf{tag}SubB"] = est(a), est(b)
    assert all(lo(sub["US10Y"][x]["tiers"]["W"]) > 0 for x in ("2011-2016", "2017-2022", "trim_top10pct_var"))
    jp_trim = sub["JP10Y"]["trim_top10pct_var"]
    m["gptfJPTrimW"], m["gptfJPTrimLabel"] = est(jp_trim["tiers"]["W"]), LABEL[jp_trim["gate_if_ge30"]]
    assert m["gptfJPTrimLabel"] == "W" and lo(jp_trim["tiers"]["W"]) > 0, "prose: Japan becomes W, with a positive lower bound, after trimming"
    jp_primary = cells["JP10Y"]["tiers"]["W"]["ci"]
    assert jp_primary[0] < 0 < jp_primary[1] and all(lo(sub["JP10Y"][x]["tiers"]["W"]) < 0 < sub["JP10Y"][x]["tiers"]["W"]["ci"][1]
                                                    for x in ("2011-2016", "2017-2022")), "prose: Japan's primary and subperiod W intervals include zero"
    abl = s["D_weekly_basis_and_rhokappa"]["ablation"][f"{MODEL}|JP10Y"]
    m["gptfJPPhaseW"], m["gptfJPCalW"] = est(abl["W-phase"]), est(abl["W-cal"])
    assert lo(abl["W-phase"]) > 0 and abl["W-cal"]["ci"][0] < 0 < abl["W-cal"]["ci"][1], "prose: positive under the phase-only basis, not the calendar-week basis"
    wt = s["C_de_wt1010"]["wt1010_reference"]
    m["gptfDEWT"] = est(wt["tiers"]["W"])
    assert wt["label"] == cells["DE10Y"]["label"] == "above_weekly" and lo(wt["tiers"]["W"]) > 0

    band = s["A_simultaneous_bands"]
    schemes = [band["schemes"][x] for x in band["scheme_order"]]
    assert len(schemes) == 4 and all(len(x["cells"]) * 4 == 128 for x in schemes)
    m["simCoef"] = str(len(schemes[0]["cells"]) * 4)
    us = lambda x, model: x["cells"][f"{model}|US10Y"]["tiers"]["W"]["simultaneous_ci_128"][0]
    mini = [us(x, "gpt-5.4-mini-2026-03-17") for x in schemes]
    assert min(mini) > 0, "prose: GPT-5.4-mini keeps a positive simultaneous lower bound in every scheme"
    m["simMiniLoMin"], m["simMiniLoMax"] = f"{min(mini):.3f}", f"{max(mini):.3f}"
    gptf = [us(x, MODEL) for x in schemes]
    assert min(gptf) > 0 and all(x["cells"][f"{MODEL}|US10Y"]["all_four_lower_positive_128"] for x in schemes)
    m["simGptfLoMin"] = f2(min(gptf))
    widen = [x["max_statistic_95_128"] / 1.96 for x in schemes]
    m["simWidenProfile"] = f"{min(widen):.1f}--{max(widen):.1f}"
    main = json.loads((RESULT.parent / "encompassing-main-20261114.json").read_text())["models"]
    assert max(cells[k]["mae_bp_median"] for k, _, _ in COUNTRIES) <= max(
        sv["mae_bp_median"] for mv in main.values() if mv["kind"] != "open" for sv in mv["series"].values()
    ), "prose: GPT-5.5's max MedAE does not exceed the earlier closed models' max"
    detected = sum(c["label"] != "none" for mm in main.values() for c in mm["series"].values()) + sum(cells[k]["label"] != "none" for k, _, _ in COUNTRIES)
    m["allDetected"] = str(detected)
    bases = s["D_weekly_basis_and_rhokappa"]["ablation"][f"{MODEL}|US10Y"]
    assert min(bases[b]["ci"][0] for b in ("W-cal", "W-cal+spl", "W-phase", "W-full")) > 0.5, "prose: GPT-5.5's U.S. lower bound stays above the other two closed models' in all four weekly spaces"
    m["simGptfDESchemes"] = str(sum(x["cells"][f"{MODEL}|DE10Y"]["all_four_lower_positive_128"] for x in schemes))
    return m


if __name__ == "__main__":
    main()
