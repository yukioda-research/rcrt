"""Generate the display of the post-hoc comparison at matched false-detection rates (#324) from its result archive only."""
from pathlib import Path
import json
import sys

HERE = Path(__file__).resolve().parent
OUT = HERE / "tables"
sys.path.insert(0, str(HERE))  # Build runs Python in isolated mode.
import tablefmt  # noqa: E402
RESULT = HERE.parents[1] / "results" / "matched-fwl-20261117.json"
EXTRA = HERE.parents[1] / "results" / "matched-fwl-extra-20261124.json"   # the same thresholds on four further coarse rules (#400)
SHOWN = ("RCRT", "RES", "RES-all", "RW", "HP", "DC", "VR", "MAE")   # cd+ stays in the archive only
COUNTRIES = ("JP10Y", "US10Y", "DE10Y", "FR10Y")
NAME = {"RCRT": r"RCRT slope $\beta_{\perp W}$", "RES": r"\hsc{res}", "RES-all": r"\hsc{res-all}", "CD+": r"\hsc{cd+}",
        "RW": r"\hsc{rw}", "HP": "High-pass slope", "DC": "Daily-change correlation", "VR": "High-pass variance ratio",
        "MAE": "Mean absolute error"}
READING = {"controlled": "controlled", "ambiguous": "contains 10\\%", "not_controlled": "above 10\\%"}
COUNTRY = {"JP10Y": "Japan", "US10Y": "U.S.", "DE10Y": "Germany", "FR10Y": "France"}
CC = {"JP10Y": "JP", "US10Y": "US", "DE10Y": "DE", "FR10Y": "FR"}
TYPE = {"week_close_hold": "wk close", "week_mean_hold": "wk mean", "week_spline": "wk spline",
        "month_close_hold": "mo close", "month_spline": "mo spline", "week_mean_mid_interp": "midpoint",
        "every7_interp": "every-7", "week_combo_iso_mean": "ISO+mean", "week_combo_phase0_2": "phase 0+2"}


def pct(x):
    return f"{100 * x:.1f}\\%"


def p0(x):
    return f"{100 * x:.0f}"


def pp(x):
    """signed percentage points; a value that rounds to zero carries no sign (0, as elsewhere in the tables)"""
    s = f"{x * 100:+.0f}"
    return ("0" if s in ("+0", "-0") else s).replace("-", "$-$")


def cond(key):
    k, t, nz = key.split("|")
    return f"{CC[k]}, {TYPE.get(t, t)}, {nz.replace('noise', '')}"


def rng_(cells, typ, nz, d):
    v = [cells[f"{k}|{typ}|noise{nz}"][d]["rate"] for k in COUNTRIES]
    return f"{p0(min(v))}\\%" if p0(min(v)) == p0(max(v)) else f"{p0(min(v))}--{p0(max(v))}\\%"


def main():
    OUT.mkdir(exist_ok=True)
    r = json.loads(RESULT.read_text())
    assert r["completed"] and r["post_hoc"] and not r["replaces_primary"] and r["reps"] == 1000
    cells, S, thr = r["cells"], r["summary"], r["thresholds"]
    out = S["outside_family"]
    # facts the prose states; fail loudly if the archive says otherwise
    assert abs(thr["RCRT"]["threshold"]) < 0.01
    assert {d: out[d]["reading"] for d in ("RCRT", "RES", "RES-all", "DC", "MAE")} == {
        "RCRT": "controlled", "RES": "controlled", "RES-all": "controlled", "DC": "controlled", "MAE": "not_controlled"}
    assert {out[d]["reading"] for d in ("CD+", "RW", "HP")} == {"ambiguous"}
    x = json.loads(EXTRA.read_text())
    assert x["completed"] and x["reps"] == 1000 and x["thresholds_from"] == RESULT.name
    XS = x["summary"]
    assert {d: XS[d]["reading"] for d in ("RCRT", "RES-all", "HP", "DC", "frozen_W")} == {
        "RCRT": "controlled", "RES-all": "not_controlled", "HP": "ambiguous", "DC": "controlled", "frozen_W": "controlled"}
    mix = "mix|week_iso|0.3"
    for d in ("RES-all", "HP"):
        for k in COUNTRIES:
            assert cells[f"{k}|{mix}|noise8"]["pairs_vs_RCRT"][d][2] < 0, (d, k)   # RCRT minus other: upper end below zero
    assert max(cells[f"{k}|{mix}|noise8"]["RES"]["rate"] for k in COUNTRIES) == 0

    rows = []
    for d in SHOWN:
        n, o, e = S["null_in_family"][d]["max"], out[d], XS[d]
        rows.append([NAME[d], f"{thr[d]['threshold']:.3f}".replace("-", "$-$"), pct(n["rate"]),
                     f"{pct(o['max']['rate'])} ({cond(o['max']['condition'])})", READING[o["reading"]],
                     f"{pct(e['max']['rate'])} ({cond(e['max']['condition'])})", READING[e["reading"]],
                     rng_(cells, mix, 2, d), rng_(cells, mix, 8, d)])
    fo, fe = S["outside_family"]["frozen_W"]["max"], XS["frozen_W"]["max"]
    rows.append(["RCRT label rule (W)", "--", pct(S["null_in_family"]["frozen_W"]["max"]["rate"]),
                 f"{pct(fo['rate'])} ({cond(fo['condition'])})", READING[S["outside_family"]["frozen_W"]["reading"]],
                 f"{pct(fe['rate'])} ({cond(fe['condition'])})", READING[XS["frozen_W"]["reading"]],
                 rng_(cells, mix, 2, "frozen_W"), rng_(cells, mix, 8, "frozen_W")])
    # Main-text prose (Section "RCRT states what it removes, at a cost in power"): the daily-change correlation never detects the 30% daily
    # mixture at 8 bp, and the largest rate at which the high-pass slope flags a coarse rule outside its calibration set exceeds RCRT's.
    assert max(cells[f"{k}|{mix}|noise8"]["DC"]["rate"] for k in COUNTRIES) == 0
    hp_coarse_max = max(out["HP"]["max"]["rate"], XS["HP"]["max"]["rate"])
    assert hp_coarse_max > max(out["RCRT"]["max"]["rate"], XS["RCRT"]["max"]["rate"])
    text = [r"\begin{table*}[!htbp]\centering\tabseven",
            r"\caption{Diagnostics at thresholds calibrated on the in-family nulls (above weekly). Each threshold is the largest 95th percentile "
            r"of the score over nine in-family coarse responders, four countries, and 2/8 bp noise in a calibration sample (1,000 samples); the last row is the "
            r"unadjusted primary sequential rule, given for reference. The remaining "
            r"columns use a separate evaluation sample (1,000 samples): the largest in-family rate, the largest rate over five outside-family constructions "
            r"(40 conditions) with its condition and the reading fixed before the computation (Wilson interval above 10\% in some condition, containing 10\%, or "
            r"neither), the same for four further coarse rules (week-mean midpoint, every-7 interpolations, and two convex combinations of weekly yardsticks; "
            r"32 conditions in a third sample of 1,000), and the detection range across countries for ISO-week mixtures with $\lambda = 0.3$. Conditions are given as country, rule, and noise (bp); "
            r"the rules are held week close and mean, week-end spline, held month close, month-end spline, week-mean midpoint, every-7 interpolation, and the "
            r"ISO-week plus held-week-mean and phase-0 plus phase-2 combinations. High-pass: deviation from a centered five-observation "
            r"moving average. The thresholds guarantee no error rate, in the evaluation sample or elsewhere, and the table is presented for comparison rather than ranking.}\label{tab:matched_fwl}",
            ]
    # two stacked panels (calibration and outside-family columns; further rules and mixtures) to stay legible in the narrow text block
    header = ["Diagnostic", "Threshold", "In-family max", "Outside-family max", "Reading", "Further coarse max", "Reading", r"$\lambda = 0.3$, 2 bp", r"$\lambda = 0.3$, 8 bp"]
    text += tablefmt.block(header, rows, "lllllllll", [[0, 1, 2, 3, 4], [0, 5, 6, 7, 8]], narrow_sep="2.5pt")
    text += [r"\end{table*}"]
    # per country x noise at lambda = 0.3 (ISO-week base): detection rates and paired differences with RCRT, as pre-specified
    diags = [d for d in SHOWN if d != "RCRT"]
    keys = [f"{k}|noise{nz}" for k in COUNTRIES for nz in (2, 8)]
    P = r["power_lambda03_week_iso"]
    rows = [["RCRT slope (rate)"] + [p0(P[k]["RCRT"]) for k in keys]]
    for d in diags:
        rows.append([NAME[d] + " (rate)"] + [p0(P[k][d]) for k in keys])
    for d in diags:
        rows.append([f"RCRT $-$ {NAME[d]}"] + [f"{pp(P[k]['pairs_vs_RCRT'][d][0])} [{pp(P[k]['pairs_vs_RCRT'][d][1])}, {pp(P[k]['pairs_vs_RCRT'][d][2])}]" for k in keys])
    text += [r"\begin{widefloat}\centering\tabseven",  # landscape in the narrow text block
             r"\caption{Detection (\%, above weekly) of ISO-week mixtures with $\lambda = 0.3$ at the matched thresholds of Table~\ref{tab:matched_fwl}, "
             r"by country and noise, and paired differences of detection with the RCRT slope on the same samples (percentage points, RCRT minus the other "
             r"diagnostic, with a McNemar-type Wald 95\% interval).}\label{tab:matched_fwl_power}",
             ]
    # two stacked panels (Japan and the U.S.; Germany and France)
    header = ["Diagnostic"] + [f"{COUNTRY[k.split('|')[0]]}, {k.split('noise')[1]} bp" for k in keys]
    text += tablefmt.block(header, rows, "l" * (1 + len(keys)), [[0, 1, 2, 3, 4], [0, 5, 6, 7, 8]])
    text += [r"\end{widefloat}"]
    (OUT / "matched_fwl.tex").write_text("\n".join(text) + "\n")
    # Main-text table (Section "RCRT states what it removes, at a cost in power"): four diagnostics at the matched thresholds. The coarse-rule column is
    # the largest rate over the nine coarse rules outside the calibration set (five outside-family and four further rules).
    coarse_max = lambda d: max(out[d]["max"]["rate"], XS[d]["max"]["rate"])
    rule_max = lambda d, t: max(v[d]["rate"] for key, v in x["cells"].items() if key.split("|")[1] == t)
    # prose: equal-weight averages of two weekly reconstructions (and the week-mean midpoint interpolation, Online Resource 1) are
    # flagged by RES-all in every sample of some condition; the high-pass maximum over the further rules is on one such average
    assert all(rule_max("RES-all", t) == 1.0 == XS["RES-all"]["max"]["rate"] for t in ("week_combo_iso_mean", "week_combo_phase0_2", "week_mean_mid_interp"))
    assert rule_max("HP", "week_combo_iso_mean") == XS["HP"]["max"]["rate"] == hp_coarse_max
    assert coarse_max("DC") < coarse_max("RCRT") < 0.05 < coarse_max("HP") < coarse_max("RES-all")
    main_name = {"DC": "Daily-change correlation", "HP": "High-pass slope", "RES-all": "Separate residual correlations",
                 "RCRT": r"Above-weekly slope $\beta_{\perp W}$"}
    mrows = [[main_name[d], f"{thr[d]['threshold']:.3f}".replace("-", "$-$"), pct(coarse_max(d)), rng_(cells, mix, 2, d), rng_(cells, mix, 8, d)]
             for d in ("DC", "HP", "RES-all", "RCRT")]
    mtext = [r"\begin{table*}[!htb]\centering\tabeight\setlength{\tabcolsep}{3.5pt}",
             r"\caption{Above-weekly detection by four diagnostics, each at a threshold set so that nine coarse rules are flagged in at most 5\% of "
             r"calibration samples (1,000 evaluation samples per condition). High-pass slope: slope of the answers on the reference after a centered "
             r"five-observation moving average is subtracted from each. Separate residual correlations: the residual correlation must exceed the "
             r"threshold against each of the nine weekly reconstructions taken one at a time. Other coarse rules: largest false-detection rate over "
             r"nine further coarse rules, four countries, and 2 and 8~bp of noise. Last two columns: range across countries of the detection rate "
             r"when a 30\% daily share is mixed into a weekly interpolation.}\label{tab:cal_compare}",
             r"\begin{tabular}{@{}lrrrr@{}}\toprule",
             r"Diagnostic & Threshold & Other coarse rules & 30\% daily, 2~bp & 30\% daily, 8~bp\\\midrule"]
    mtext += [" & ".join(row) + r"\\" for row in mrows]
    mtext += [r"\bottomrule\end{tabular}", r"\end{table*}"]
    (OUT / "matched_main.tex").write_text("\n".join(mtext) + "\n")
    assert thr["HP"]["threshold"] > 0.1   # prose: the high-pass slope needs a threshold well above the zero of the label rule
    m = {"mfRCRTThr": f"{thr['RCRT']['threshold']:.3f}".replace("-", "$-$"), "mfHPThr": f"{thr['HP']['threshold']:.3f}",
         "mfMAEOut": pct(out["MAE"]["max"]["rate"]), "mfHPOut": pct(out["HP"]["max"]["rate"]),
         "mfHPExtra": pct(XS["HP"]["max"]["rate"]), "mfHPCoarseMax": pct(hp_coarse_max), "mfResAllExtra": pct(XS["RES-all"]["max"]["rate"]),
         "mfRCRTCoarseMax": pct(max(out["RCRT"]["max"]["rate"], XS["RCRT"]["max"]["rate"])), "mfVRNull": pct(S["null_in_family"]["VR"]["max"]["rate"])}
    assert S["null_in_family"]["VR"]["max"]["wilson95"][0] > 0.05   # prose: an example of a matched threshold not holding
    (OUT / "matched_fwl_macros.tex").write_text("\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in m.items()) + "\n")


if __name__ == "__main__":
    main()
