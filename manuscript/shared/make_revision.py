"""Generate displays of the post-hoc revision analyses (#294) from the checked result archive only."""
from pathlib import Path
import json
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))  # Build runs Python in isolated mode.
import tablefmt  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "tables"
RES = HERE.parents[1] / "results"
RESULT = RES / "revision-20261116-checked.json"
SENS = RES / "gpt55-sensitivity-20261206.json"   # the same offline analyses for the later-acquired GPT-5.5 (rows after the seven models)
COUNTRIES = ("JP10Y", "US10Y", "DE10Y", "FR10Y")
OPUS, MINI, LATER = "claude-opus-4-5-20251101", "gpt-5.4-mini-2026-03-17", "gpt-5.5-2026-04-23"
SHORT = {"llama33-70b-awq": "Llama 3.3 70B", "gemma3-27b": "Gemma 3 27B", "gemma3-12b": "Gemma 3 12B", "olmo31-32b": "Olmo 3.1 32B",
         "gptoss-120b": "gpt-oss-120b", OPUS: "Opus 4.5", MINI: "GPT-5.4-mini", LATER: "GPT-5.5"}
# the abbreviations of Table 11 (tab:full_tiers), for the 32-row decomposition table set as one panel in the narrow text block
ABBR = {"llama33-70b-awq": "Llama", "gemma3-27b": "G27B", "gemma3-12b": "G12B", "olmo31-32b": "Olmo", "gptoss-120b": "OSS", OPUS: "Opus", MINI: "Mini",
        LATER: "GPT-5.5"}
BASES = ("W-cal", "W-cal+spl", "W-phase", "W-full")
BASE_TEX = {"W-cal": r"$\mathcal{V}^{\mathrm{cal}}_W$", "W-cal+spl": r"$\mathcal{V}^{\mathrm{cal+spl}}_W$",
            "W-phase": r"$\mathcal{V}^{\mathrm{phase}}_W$", "W-full": r"$\mathcal{V}_W$"}


def f2(x):
    return tablefmt.unsigned_zero(f"{x:.2f}").replace("-", "$-$")


def ci(v):
    end = lambda x: tablefmt.unsigned_zero(f"{x:.{tablefmt.bound_digits(x)}f}").replace("-", "$-$")
    return f"[{end(v[0])}, {end(v[1])}]"


def pct(x):
    return f"{100 * x:.0f}\\%"


def table(name, caption, label, columns, header, rows, star=True, narrow_groups=None, narrow_sep=None, narrow_merge=False):
    env = "table*" if star else "table"
    text = [rf"\begin{{{env}}}[!htb]\centering\tabseven", r"\caption{" + caption + r"}\label{" + label + "}",
            *tablefmt.block(header, rows, columns, narrow_groups=narrow_groups, narrow_sep=narrow_sep, narrow_merge=narrow_merge), rf"\end{{{env}}}"]
    (OUT / name).write_text("\n".join(text) + "\n")


def main():
    OUT.mkdir(exist_ok=True)
    r = json.loads(RESULT.read_text())
    primary = json.loads((RES / "encompassing-main-20261114.json").read_text())
    sens = json.loads(SENS.read_text())
    later = json.loads((RES / "encompassing-gpt55-20261123.json").read_text())["models"][LATER]["series"]
    assert sens["model"] == LATER and sens["post_hoc"]
    assert r["ablation_synthetic"]["w_full_reproduces_saved_calibration"] and not r["ablation_synthetic"]["mismatches"]
    m = {}

    # 1 coarse reconstructions versus real answers
    co = r["coarse"]
    dc = json.loads((RES / "daily-change-20261124.json").read_text())  # daily-change correlation of the same responses (#400)
    names = {"year_trend": "Within-year linear trend", "month_end": "Month-end interpolation", "month_spline": "Month-end spline",
             "week_mean_hold": "Held week mean", "week_iso": "ISO-week interpolation", "week_spline": "Week-end spline"}
    rows = []
    for name, title in names.items():
        row = [title]
        for k in COUNTRIES:
            c = co["cells"][f"{k}|{name}|none"]
            row.append(f"{c['medae_bp']:.2f} / {f2(dc['cells'][f'{k}|{name}'])} / {f2(c['points']['W'])}")
        rows.append(row)
    for model in (OPUS, MINI):
        row = [SHORT[model] + " (answers)"]
        for k in COUNTRIES:
            c = co["real"][f"{model}|{k}"]
            row.append(f"{c['medae_bp']:.2f} / {f2(dc['real'][f'{model}|{k}']['dc'])} / {f2(c['points']['W'])}")
        rows.append(row)
    row = [SHORT[LATER] + " (answers)"]
    for k in COUNTRIES:
        c = sens["E_errors_and_daily_change"]["series"][k]
        assert c["points"]["W"] == later[k]["tiers"]["W"]["point"] and c["valid_blocks"] == 60
        row.append(f"{c['medae_bp']:.2f} / {f2(c['daily_change_corr'])} / {f2(c['points']['W'])}")
    rows.append(row)
    table("rev_coarse.tex", "Error and local correlation of deterministic coarse reconstructions of the reference on the 60 primary blocks, "
          "without noise and without rounding, next to the closed models. Each cell gives MedAE (bp) / daily-change correlation (pooled over adjacent-day pairs) / "
          r"$\beta_{\perp W}$. Rounding to two decimals changes no conclusion (code repository). Coarse reconstructions are built on the whole series, as in the calibration.",
          "tab:rev_coarse", "lllll", ["Response", "JP", "US", "DE", "FR"], rows, narrow_groups=[[0, 1, 2], [0, 3, 4]])
    example_rows = []
    for country, title in (("JP10Y", "Japan"), ("US10Y", "U.S.")):
        key = f"{OPUS}|{country}"
        for response, record, correlation in (
            ("Weekly interpolation", co["cells"][f"{country}|week_iso|none"], dc["cells"][f"{country}|week_iso"]),
            ("Opus 4.5", co["real"][key], dc["real"][key]["dc"]),
        ):
            example_rows.append([title, response, f"{record['medae_bp']:.2f}", f2(correlation), f2(record["points"]["W"])])
    header = ["Country", "Response", "MedAE (bp)", "Daily-change corr.", r"$\beta_{\perp W}$"]
    (OUT / "cal_example.tex").write_text("\n".join(tablefmt.block(header, example_rows, "llrrr")) + "\n")
    wk = co["cells"]["JP10Y|week_iso|none"]
    m["revCoarseJPMedAE"] = f"{wk['medae_bp']:.2f}"
    m["revCoarseJPDC"] = f"{dc['cells']['JP10Y|week_iso']:.2f}"
    m["revOpusJPDC"] = f"{dc['real'][OPUS + '|JP10Y']['dc']:.2f}"
    # prose: the coarse reconstruction exceeds the model's Japanese answers on this conventional diagnostic
    assert dc["cells"]["JP10Y|week_iso"] > dc["real"][OPUS + "|JP10Y"]["dc"]
    m["revCoarseJPW"] = f2(wk["points"]["W"])
    wk_us = co["cells"]["US10Y|week_iso|none"]
    m["revCoarseUSMedAE"] = f"{wk_us['medae_bp']:.2f}"
    # prose: U.S. answers beat weekly interpolation in error, Japanese answers do not
    assert co["real"][OPUS + "|US10Y"]["medae_bp"] < wk_us["medae_bp"] and co["real"][OPUS + "|JP10Y"]["medae_bp"] > wk["medae_bp"]
    m["revOpusJPRhoCD"] = f"{co['real'][OPUS + '|JP10Y']['rho_cd_5point']:.2f}"
    weekly = [co["cells"][f"JP10Y|{n}|none"]["medae_bp"] for n in ("week_mean_hold", "week_iso", "week_spline")]
    all_models = [co["real"][f"{mm}|JP10Y"]["medae_bp"] for mm in primary["models"]]
    assert max(weekly) <= min(all_models), "prose states every model's Japanese MedAE is at least the weekly reconstructions'"
    m["revCoarseJPWeeklyMax"] = f"{max(weekly):.2f}"

    # 2 anchor-only slope magnitudes
    an = r["anchor"]
    top = an["upper_end"]["W_over_all_six"]
    m["revAnchorTop"] = f"{top['max_q975']:.2f}"
    us_top = max(v["W"]["q975"] for key, v in an["cells"].items() if key.startswith("US10Y|"))
    m["revAnchorTopUS"] = f"{us_top:.2f}"
    medians = [v["W"]["median"] for v in an["cells"].values()]   # prose: "typically near zero"
    mini_us = primary["models"][MINI]["series"]["US10Y"]["tiers"]["W"]["point"]
    # prose: the U.S. tail of the outside rules is below GPT-5.4-mini's point estimate and below the Japanese tail
    assert us_top < mini_us and us_top < top["max_q975"] and max(abs(x) for x in medians) < 0.1
    assert max(v["W"]["q975"] for key, v in an["cells"].items() if key.startswith("JP10Y|")) == top["max_q975"], "prose: the largest tail is Japanese"
    noisy = {key.split("|", 1)[1] for key in an["cells"] if not key.endswith("|noise0")}
    assert len(noisy) == 12 and all(an["cells"][f"JP10Y|{c}"]["W"]["q975"] > an["cells"][f"US10Y|{c}"]["W"]["q975"] for c in noisy), \
        "prose: for each of the six rules at both noise levels, the Japanese tail exceeds the U.S. tail"
    lows = {mm: primary["models"][mm]["series"]["US10Y"]["tiers"]["W"]["ci"][0] for mm in (OPUS, MINI)}
    m["revOpusUSWLo"], m["revMiniUSWLo"] = f"{lows[OPUS]:.2f}", f"{lows[MINI]:.2f}"
    # the prose is written for this ordering; fail loudly if the archive says otherwise
    assert lows[OPUS] < top["max_q975"] and lows[MINI] < top["max_q975"], "prose: neither lower bound exceeds the overall upper end"
    assert lows[MINI] < us_top < lows[OPUS], "prose: U.S.-only upper end lies between the two lower bounds"
    resp = {"weekly_linear": "Week-end linear", "weekly_quadratic": "Week-end quadratic time", "weekly_state": "Week-end state switch",
            "weekly_lag5": "Week-end, lag 5 obs.", "weekly_hermite": "Week-end shape-preserving cubic", "monthly_state": "Month-end state switch"}
    rows = []
    for name, title in resp.items():
        for tier in (("M", "W") if name == "monthly_state" else ("W",)):
            row = [title, r"$\beta_{\perp " + tier + "}$"]
            for noise in (0, 2, 8):
                cells = [an["cells"][f"{k}|{name}|noise{noise}"][tier] for k in COUNTRIES]
                if noise == 0:
                    row.append(f"{f2(min(c['median'] for c in cells))} to {f2(max(c['median'] for c in cells))}")
                else:
                    row.append(f"{f2(min(c['median'] for c in cells))} to {f2(max(c['median'] for c in cells))}; {f2(max(c['q975'] for c in cells))}")
            row.append(f2(max(an["cells"][f"US10Y|{name}|noise{n}"][tier]["q975"] for n in (0, 2, 8))))
            rows.append(row)
    table("rev_anchor.tex", "Magnitude of the slopes produced by the six anchor-only responders of Section~\\ref{sec:critical_stress} (same blocks, noise levels, "
          "500 replicates, and seed). Columns give the range of replicate medians across countries and, after the semicolon, the maximum 97.5th percentile "
          "across countries; 0 bp is a single deterministic value per country. The last column is the maximum 97.5th percentile over U.S.\\ conditions. "
          "These values describe only the six responders tested and do not replace the decision threshold.",
          "tab:rev_anchor", "llllll", ["Responder", "Slope", "0 bp", "2 bp", "8 bp", "U.S.\\ max"], rows, narrow_groups=[[0, 1, 2, 3], [0, 1, 4, 5]], narrow_merge=True)

    # 3 weekly-basis ablation
    sc = r["ablation_synthetic"]["scenarios"]
    labels = {"week_phase_0|miss0": "Phase-0 interpolation", "week_phase_2|miss0": "Phase-2 interpolation",
              "week_mean_mid_interp|miss0": "Week-mean midpoint interpolation", "every7_interp|miss0": "Every-7 interpolation",
              "week_combo_phase0_2|miss0": "Phase 0+2 combination", "week_iso|miss0": "ISO-week interpolation",
              "week_close_hold|miss0": "Held week close", "week_mean_hold|miss0": "Held week mean",
              "week_iso_ar08|miss0": "ISO-week, AR(1) noise", "week_combo_iso_mean|miss0": "ISO-week + week mean",
              "const_mean|miss0": "Constant", "month_end|miss0": "Month-end interpolation",
              "mix|week_iso|0.05|miss0": r"Mixture, ISO-week, $\lambda = 0.05$", "mix|month_end|0.05|miss0": r"Mixture, month-end, $\lambda = 0.05$",
              "mix|week_iso|0.2|miss0": r"Mixture, ISO-week, $\lambda = 0.2$", "partial|0.1|miss0": "10\\% exact days",
              "daily|miss0": "Exact daily"}
    rows = []
    for key, title in labels.items():
        cells = list(sc[key]["cells"].values())
        row = [title, "null" if sc[key]["role"] == "null" else "alternative"]
        for b in BASES:
            vals = [c["variants"][b]["single_W"]["rate"] for c in cells]
            row.append(f"{100 * min(vals):.1f}--{100 * max(vals):.1f}")
        rows.append(row)
    table("rev_ablation.tex", "Weekly-basis ablation on the calibration samples (identical synthetic samples and bootstrap weights for every basis; "
          r"the full basis reproduces the saved calibration exactly). Entries are the range over four countries $\times$ $\{2, 8\}$ bp of the single-tier "
          r"rate $\mathrm{CI}_{2.5}(\beta_{\perp W}) > 0$ (\%, 500 samples each). $\mathcal{V}^{\mathrm{cal}}_W$ adds the held week mean, held week close and "
          r"ISO-week interpolation to $\mathcal{V}_M$; $\mathcal{V}^{\mathrm{cal+spl}}_W$ adds the week-end spline; $\mathcal{V}^{\mathrm{phase}}_W$ adds only "
          r"the five phase-shifted interpolations; $\mathcal{V}_W$ is the full basis. Selected scenarios; all 43 scenarios and paired McNemar-form differences are in the code repository.",
          "tab:rev_ablation", "llrrrr", ["Synthetic response", "Role", *[BASE_TEX[b] for b in BASES]], rows, narrow_sep="4pt")
    rows = []
    real = r["real"]["ablation"]
    for model in (OPUS, MINI):
        for k in COUNTRIES:
            v = real[f"{model}|{k}"]
            # caption: the full-basis column equals Table 11 (two code paths; they agree to round-off, not to the last bit)
            main_w = primary["models"][model]["series"][k]["tiers"]["W"]
            assert all(abs(x - y) < 1e-12 for x, y in zip([v["W-full"]["point"], *v["W-full"]["ci"]], [main_w["point"], *main_w["ci"]], strict=True))
            rows.append([SHORT[model], k[:2], *[f"{f2(v[b]['point'])} {ci(v[b]['ci'])}" for b in BASES]])
    real55 = sens["D_weekly_basis_and_rhokappa"]["ablation"]
    for k in COUNTRIES:
        v = real55[f"{LATER}|{k}"]
        # caption: the full-basis column equals Table 11, which lists GPT-5.5 from its own archive
        assert abs(v["W-full"]["point"] - later[k]["tiers"]["W"]["point"]) < 1e-12 and v["W-full_saved_ci"] == later[k]["tiers"]["W"]["ci"]
        assert all(abs(a - b) < 1e-12 for a, b in zip(v["W-full"]["ci"], later[k]["tiers"]["W"]["ci"]))
        rows.append([SHORT[LATER], k[:2], *[f"{f2(v[b]['point'])} {ci(v[b]['ci'])}" for b in BASES]])
    table("rev_ablation_real.tex", r"Closed-model $\beta_{\perp W}$ and 95\% block-bootstrap intervals under the four weekly bases, using the primary table's "
          r"own bootstrap weights (the full-basis column equals Table~\ref{tab:full_tiers}). Open-weight cells are in the code repository.",
          "tab:rev_ablation_real", "llllll", ["Model", "Series", *[BASE_TEX[b] for b in BASES]], rows, narrow_groups=[[0, 1, 2, 3], [0, 1, 4, 5]])

    def maxrate(key, base):
        return max(c["variants"][base]["single_W"]["rate"] for c in sc[key]["cells"].values())
    phase_nulls = ("week_phase_0|miss0", "week_phase_2|miss0", "week_mean_mid_interp|miss0", "every7_interp|miss0", "week_combo_phase0_2|miss0")
    cal_nulls = ("week_iso|miss0", "week_close_hold|miss0", "week_mean_hold|miss0", "week_iso_ar08|miss0", "week_combo_iso_mean|miss0")
    m["revAblPhaseMax"] = pct(max(maxrate(k, b) for k in phase_nulls for b in ("W-cal", "W-cal+spl")))
    m["revAblPhaseFull"] = pct(max(maxrate(k, "W-full") for k in phase_nulls))
    m["revAblCalMax"] = pct(max(maxrate(k, "W-phase") for k in cal_nulls))
    m["revAblCalFull"] = pct(max(maxrate(k, "W-full") for k in cal_nulls))
    m["revAblPowerFull"] = pct(maxrate("mix|week_iso|0.05|miss0", "W-full"))
    # prose (Section "RCRT states what it removes, at a cost in power"): the price of the phase-shifted interpolations for fully daily answers, Japan at 8 bp
    dj = sc["daily|miss0"]["cells"]["JP10Y|noise8"]["variants"]
    one = lambda v: f"{100 * v:.1f}\\%"
    m["revAblDailyJPCal"], m["revAblDailyJPFull"] = one(dj["W-cal+spl"]["single_W"]["rate"]), one(dj["W-full"]["single_W"]["rate"])
    # the same nested pair for the five phase-shifted and fixed-step nulls: largest false single-tier W rate without and with the phase components
    m["revAblPhaseNoPhase"] = one(max(maxrate(k, "W-cal+spl") for k in phase_nulls))
    m["revAblPhaseWith"] = one(max(maxrate(k, "W-full") for k in phase_nulls))
    assert dj["W-full"]["single_W"]["rate"] == dj["W-full"]["gate_W"]["rate"] < dj["W-cal+spl"]["single_W"]["rate"]
    assert all(c["variants"][b]["single_W"]["rate"] == 1.0 for key, c in sc["daily|miss0"]["cells"].items() if key != "JP10Y|noise8" for b in BASES)
    m["revAblPowerMax"] = pct(max(maxrate("mix|week_iso|0.05|miss0", b) for b in BASES))
    def paired(keys, label):
        """Nested-pair single-tier differences (to-basis minus from-basis) whose Wald interval excludes zero."""
        d = [c["pairs"][label]["single_W"] for k in keys for c in sc[k]["cells"].values()]
        sig = [x["diff"] for x in d if x["excludes_zero"]]
        return len(d), sig
    n, sig = paired(phase_nulls, "phase_5")
    m["revPairPhaseN"], m["revPairPhaseUp"], m["revPairPhaseTot"], m["revPairPhaseMax"] = str(sum(x < 0 for x in sig)), str(sum(x > 0 for x in sig)), str(n), f"{-100 * min(sig):.0f}"
    n, sig = paired(cal_nulls, "calendar_3_and_spline")
    m["revPairCalN"], m["revPairCalUp"], m["revPairCalTot"], m["revPairCalMax"] = str(sum(x < 0 for x in sig)), str(sum(x > 0 for x in sig)), str(n), f"{-100 * min(sig):.0f}"
    n, sig = paired(("mix|week_iso|0.05|miss0", "mix|month_end|0.05|miss0"), "phase_5")
    m["revPairPowerN"], m["revPairPowerUp"], m["revPairPowerTot"], m["revPairPowerMax"] = str(sum(x < 0 for x in sig)), str(sum(x > 0 for x in sig)), str(n), f"{-100 * min(sig):.0f}"
    assert m["revPairPhaseUp"] == "0" and m["revPairPowerUp"] == "0", "prose reports only decreases for these pairs"
    # prose: the minimum over all three closed models and the four weekly bases
    us_lo = min([real[f"{mm}|US10Y"][b]["ci"][0] for mm in (OPUS, MINI) for b in BASES] + [real55[f"{LATER}|US10Y"][b]["ci"][0] for b in BASES])
    assert us_lo > 0
    m["revAblUSLoMin"] = f"{us_lo:.2f}"
    oj = real[f"{OPUS}|JP10Y"]
    m["revAblOpusJPCal"] = f"{f2(oj['W-cal']['point'])}~{ci(oj['W-cal']['ci'])}"
    m["revAblOpusJPFull"] = f"{f2(oj['W-full']['point'])}~{ci(oj['W-full']['ci'])}"
    assert oj["W-cal"]["ci"][0] > 0 and oj["W-full"]["ci"][0] < 0 < oj["W-full"]["ci"][1]

    # 4 residual correlation and amplitude ratio
    rk = r["real"]["rhokappa"]
    rows = []
    for model, rec in primary["models"].items():
        for k in COUNTRIES:
            v = rk[f"{model}|{k}"]
            if v.get("undecidable"):
                continue
            rows.append([ABBR[model], k[:2], *[f"{f2(v[t]['rho'])} {ci(v[t]['rho_ci'])}" for t in ("Y", "M", "W")],
                         *[f"{f2(v[t]['kappa'])}" for t in ("Y", "M", "W")]])
    rk55 = sens["D_weekly_basis_and_rhokappa"]["rhokappa"]
    for k in COUNTRIES:
        v = rk55[f"{LATER}|{k}"]
        assert not v.get("undecidable")
        rows.append([ABBR[LATER], k[:2], *[f"{f2(v[t]['rho'])} {ci(v[t]['rho_ci'])}" for t in ("Y", "M", "W")],
                     *[f"{f2(v[t]['kappa'])}" for t in ("Y", "M", "W")]])
    table("rev_rhokappa.tex", r"\raggedright Decomposition of each slope into residual correlation and amplitude ratio, $\beta_{\perp T} = \rho_T \kappa_T$, with "
          r"$\rho_T =\nobreak \sum_b (M_{T,b} a_b)^\top (M_{T,b} y_b) / \{\sum_b \|M_{T,b} a_b\|^2 \sum_b \|M_{T,b} y_b\|^2\}^{1/2}$ and "
          r"$\kappa_T = \{\sum_b \|M_{T,b} a_b\|^2 / \sum_b \|M_{T,b} y_b\|^2\}^{1/2}$. Intervals for $\rho$ use the primary table's bootstrap weights; "
          r"$\kappa$ intervals are in the code repository. Descriptive only.",
          "tab:rev_rhokappa", "llllllll", ["Model", "Series", r"$\rho_Y$", r"$\rho_M$", r"$\rho_W$", r"$\kappa_Y$", r"$\kappa_M$", r"$\kappa_W$"], rows, narrow_sep="2.5pt")
    for model, tag in ((OPUS, "Opus"), (MINI, "Mini")):
        v = rk[f"{model}|US10Y"]["W"]
        m[f"rev{tag}USRho"] = f"{f2(v['rho'])}~{ci(v['rho_ci'])}"
        m[f"rev{tag}USKappa"] = f"{f2(v['kappa'])}~{ci(v['kappa_ci'])}"
    v = rk[f"{OPUS}|JP10Y"]["W"]
    m["revOpusJPRho"] = f"{f2(v['rho'])}~{ci(v['rho_ci'])}"
    m["revOpusJPKappa"] = f"{f2(v['kappa'])}"
    (OUT / "revision_macros.tex").write_text("\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in m.items()) + "\n")


if __name__ == "__main__":
    main()
