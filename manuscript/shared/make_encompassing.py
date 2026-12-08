"""Render all RCRT (formerly Encompassing RCRT) tables, figures, and prose macros from saved JSON results.

Inputs (strictly read-only):
  - results/encompassing-main-20261114.json
  - results/encompassing-calibration-20261114.json
  - results/encompassing-calibration-dc-20261124.json (same-seed rerun adding the daily-change correlation and high-pass slope)
  - results/daily-change-20261124.json (daily-change correlation of every model cell)
  - results/encompassing-robustness-20261114.json
  - results/us-label-check-20261114.json
  - results/us-label-check-mini-20261115.json
  - results/rcrt-factors-20261111.json (Olmo public corpus counts only)
  - experiments/resolution-manifest.json (sample seed & earlier overlap counts)

Uses standard library only so scripts/build_latex.py works with plain python3.
"""
from __future__ import annotations

import json
from statistics import NormalDist
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1] / "results"
EXPS = HERE.parents[1] / "experiments"
OUT = HERE / "tables"
sys.path.insert(0, str(HERE))  # Build runs Python in isolated mode.
from control_warnings import control_warnings, primary_flags
import tablefmt

COUNTRIES = [("JP10Y", "Japan"), ("US10Y", "U.S."), ("DE10Y", "Germany"), ("FR10Y", "France")]
C_MAP = dict(COUNTRIES)
LABELS = {"above_weekly": "W", "above_monthly": "M", "above_year": "Y", "none": "ND", "undecidable": "UD"}
NAMES = {
    "llama33-70b-awq": "Llama 3.3 70B",
    "gemma3-27b": "Gemma 3 27B",
    "gemma3-12b": "Gemma 3 12B",
    "olmo31-32b": "Olmo 3.1 32B",
    "gptoss-120b": "gpt-oss-120b",
    "claude-opus-4-5-20251101": "Opus 4.5",
    "gpt-5.4-mini-2026-03-17": "GPT-5.4-mini",
    "gpt-5.5-2026-04-23": "GPT-5.5",
}
SHORT = {
    "llama33-70b-awq": "Llama",
    "gemma3-27b": "G27B",
    "gemma3-12b": "G12B",
    "olmo31-32b": "Olmo",
    "gptoss-120b": "OSS",
    "claude-opus-4-5-20251101": "Opus",
    "gpt-5.4-mini-2026-03-17": "Mini",
    "gpt-5.5-2026-04-23": "GPT-5.5",   # written in full in Table 11 (as in make_revision.ABBR)
}
LATER = "gpt-5.5-2026-04-23"  # acquired after the seven-model results; shown as a separate row or after them, never pooled into their counts
MODELS_META = [
    ("llama33-70b-awq", "Llama 3.3 70B Instruct (AWQ)", "open, 4-bit", r"Dec 2023 \citep{llama2024}"),
    ("gemma3-27b", "Gemma 3 27B IT", "open", r"Aug 2024 \citep{gemma2025}"),
    ("gemma3-12b", "Gemma 3 12B IT", "open", r"Aug 2024 \citep{gemma2025}"),
    ("olmo31-32b", "Olmo 3.1 32B Instruct", "open", r"web data to Dec 2024 \citep{olmo2025}"),
    ("gptoss-120b", "gpt-oss-120b", "open, reasoning", r"Jun 2024 \citep{openai2025}"),
    ("claude-opus-4-5-20251101", r"\texttt{claude-opus-4-5-20251101}", "closed, Batch API", "reliable May 2025, training Aug 2025 (vendor)"),
    ("gpt-5.4-mini-2026-03-17", r"\texttt{gpt-5.4-mini-2026-03-17}", "closed, Batch API, low reasoning", "Aug 2025 (vendor)"),
]
SC_LABELS = {
    "const_mean|miss0": "Constant mean",
    "pure_noise|miss0": "Pure noise",
    "year_mean|miss0": "Annual mean",
    "year_trend|miss0": "Annual linear trend",
    "month_mean|miss0": "Monthly mean",
    "month_close_hold|miss0": "Month close, held",
    "month_end|miss0": "Month-end interpolation",
    "month_spline|miss0": "Month-end spline",
    "week_mean_hold|miss0": "Week mean, held",
    "week_close_hold|miss0": "Week close, held",
    "week_iso|miss0": "ISO-week interpolation",
    "week_phase_0|miss0": "Phase-0 weekly interp.",
    "week_phase_2|miss0": "Phase-2 weekly interp.",
    "week_spline|miss0": "Week-end spline",
    "biweek_end_interp|miss0": "Biweekly interpolation",
    "week_mean_mid_interp|miss0": "Week-mean midpoint interp.",
    "every7_interp|miss0": r"Every-7-obs.\ interpolation",
    "every10_interp|miss0": r"Every-10-obs.\ interpolation",
    "week_combo_iso_mean|miss0": r"0.5\,ISO + 0.5\,week mean",
    "week_combo_phase0_2|miss0": r"0.5\,phase-0 + 0.5\,phase-2",
    "week_iso_round_5|miss0": "ISO-week rounded (5 bp)",
    "week_iso_ar08|miss0": r"ISO-week + AR(1) 0.8",
    "week_iso|miss0.05": r"ISO-week (5\% missing)",
    "week_combo_iso_mean|miss0.05": r"0.5\,ISO+mean (5\% missing)",
    "daily|miss0": "Exact daily (true signal)",
    "daily|miss0.05": r"Exact daily (5\% missing)",
}


def load(name: str) -> dict:
    return json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8"))


def write(name: str, text: str) -> None:
    OUT.mkdir(exist_ok=True)
    (OUT / name).write_text(text if text.endswith("\n") else text + "\n", encoding="utf-8")


def m(x: float | None, f: str = ".2f") -> str:
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "--"
    s = tablefmt.unsigned_zero(format(x, f))
    return r"\ensuremath{-}" + s[1:] if s.startswith("-") else s


def pct(x: float, dec: int = 1) -> str:
    return f"{x * 100:.{dec}f}\\%"


def bound(x: float, f: str) -> str:
    """Interval end; one more decimal when rounding would hide its sign (labels read the lower bound against 0)."""
    if x is None or not math.isfinite(x):
        return m(x, f)
    return m(x, f".{tablefmt.bound_digits(x, int(f[1:-1]))}f")


def ci(v: dict | None, f: str = ".2f") -> str:
    if v is None or v.get("point") is None:
        return "--"
    return f"{m(v['point'], f)} [{bound(v['ci'][0], f)}, {bound(v['ci'][1], f)}]"


def make_table(name: str, caption: str, label: str, header: list[str], rows: list[list[str] | str], cols: str,
               env: str = "table", size: str = r"\tabeight", place: str = "t", groups: list[list[int]] | None = None,
               narrow_cols: str | None = None, narrow_groups: list[list[int]] | None = None, narrow_sep: str | None = None,
               narrow_merge: bool = False) -> None:
    # groups: column indices of stacked panels (tablefmt.panels), for tables too wide to be legible as one panel;
    # narrow_cols / narrow_groups / narrow_sep: column specification / panels / column separation in the narrow text block
    out = [
        "% generated by make_encompassing.py; do not edit",
        rf"\begin{{{env}}}[{place}]\centering\setlength{{\tabcolsep}}{{3.5pt}}{size}",
        f"\\caption{{{caption}}}\\label{{{label}}}",
    ]
    out += tablefmt.block(header, rows, cols, groups, narrow_groups, narrow_cols, narrow_sep, narrow_merge)
    out += [f"\\end{{{env}}}"]
    write(name, "\n".join(out))


def make_longtable(name: str, caption: str, label: str, header: list[str], rows: list[list[str]], cols: str,
                   size: str = r"\tabeight\setlength{\tabcolsep}{4.5pt}", keep_together: bool = False,
                   landscape: str | None = None, narrow_cols: str | None = None) -> None:
    # keep_together: short tables must not split across pages (rows end with \\* so longtable never breaks).
    body = [" & ".join(r) + (r" \\*" if keep_together else r" \\") for r in rows]
    out = ["% generated by make_encompassing.py; do not edit"]
    out += tablefmt.longtable(caption, label, " & ".join(header), len(header), body, cols, size, landscape, breakable=not keep_together, narrow_cols=narrow_cols)
    write(name, "\n".join(out))


def render_macros(main_d: dict, cal_d: dict, rob_d: dict, chk_d: dict | None = None) -> None:
    man = json.loads((EXPS / "resolution-manifest.json").read_text(encoding="utf-8"))
    ov = man["overlap_with_earlier_questions"]

    models = main_d["models"]
    opus = models["claude-opus-4-5-20251101"]["series"]
    mini = models["gpt-5.4-mini-2026-03-17"]["series"]

    # Seed & B=20k stability counts + detected-cell control denominators
    n_cells = 0
    n_detected = 0
    n_seed_exact = 0
    n_b20k_match = 0
    n_detected_fake_zero = 0
    n_detected_unflagged = 0
    for mv in models.values():
        for sv in mv["series"].values():
            n_cells += 1
            ss = sv["seed_stability"]
            if len(ss["label_counts"]) == 1:
                n_seed_exact += 1
            if ss["b20k_label"] == sv["label"]:
                n_b20k_match += 1
            if sv["label"] not in ("none", "undecidable"):
                n_detected += 1
                if ss["fake_flag_count"] == 0 and control_warnings(sv)["shifted_date"] is False:
                    n_detected_fake_zero += 1
                warnings = control_warnings(sv)
                if warnings["shifted_date"] is False and warnings["post_target_only"] is False:
                    n_detected_unflagged += 1

    # Calibration summaries across null/outside-family scenarios
    null_keys = [k for k in SC_LABELS if not k.startswith("daily|")]
    weekly_null_keys = [k for k in null_keys if cal_d["scenarios"][k]["expected"] == "above_monthly"]
    worst_null_max = max(cal_d["scenarios"][k]["enc_max"] for k in null_keys)
    worst_null_key = max(null_keys, key=lambda k: cal_d["scenarios"][k]["enc_max"])
    worst_weekly_null_max = max(cal_d["scenarios"][k]["enc_max"] for k in weekly_null_keys)
    worst_weekly_null_mean = max(cal_d["scenarios"][k]["enc_mean"] for k in weekly_null_keys)

    res_all_null_max = max(cal_d["scenarios"][k]["res_all_max"] for k in null_keys)
    res_all_week_max = max(cal_d["scenarios"][k]["res_all_max"] for k in weekly_null_keys)
    res_all_mid_max = cal_d["scenarios"]["week_mean_mid_interp|miss0"]["res_all_max"]
    single_bw_null_max = max(cal_d["scenarios"][k]["single_bw_max"] for k in null_keys)
    subweekly_null_keys = [k for k in null_keys if cal_d["scenarios"][k]["expected"] in ("none", "above_year")]
    const_pure_enc_max = max(cal_d["scenarios"][k]["enc_max"] for k in ("const_mean|miss0", "pure_noise|miss0"))
    subweekly_enc_w_max = max(
        cv["enc"]["classes"]["above_weekly"]
        for k in subweekly_null_keys
        for cv in cal_d["scenarios"][k]["cells"].values()
    )
    subweekly_sbw_max = max(cal_d["scenarios"][k]["single_bw_max"] for k in subweekly_null_keys)

    me_sc = cal_d["scenarios"]["month_end|miss0"]
    me_dc_2 = [me_sc["cells"][f"{k}|noise2"]["DC"]["rate"] for k, _ in COUNTRIES]
    wi_hp_2 = [cal_d["scenarios"]["week_iso|miss0"]["cells"][f"{k}|noise2"]["HP"]["rate"] for k, _ in COUNTRIES]
    me_enc_2 = [me_sc["cells"][f"{k}|noise2"]["enc"]["rate"] for k, _ in COUNTRIES]

    wh_sc = cal_d["scenarios"]["week_mean_hold|miss0"]
    wh_res_2 = [wh_sc["cells"][f"{k}|noise2"]["RES"]["rate"] for k, _ in COUNTRIES]
    wh_enc_2 = [wh_sc["cells"][f"{k}|noise2"]["enc"]["rate"] for k, _ in COUNTRIES]

    wm_sc = cal_d["scenarios"]["week_mean_mid_interp|miss0"]
    wm_res_max = wm_sc["res_max"]
    wm_enc_max = wm_sc["enc_max"]

    d_sc = cal_d["scenarios"]["daily|miss0"]
    d_two_min = min(d_sc["cells"][f"{k}|noise2"]["enc"]["rate"] for k, _ in COUNTRIES)
    d_sbw_two_min = min(d_sc["cells"][f"{k}|noise2"]["single_betaW"]["rate"] for k, _ in COUNTRIES)
    d_eight_jp = d_sc["cells"]["JP10Y|noise8"]["enc"]["rate"]

    pf = cal_d["power_floor"]
    # Main-text prose: Japan never reaches the 80% criterion at a smaller daily share than another country (an unreached floor
    # counts as larger than any tested share), all four countries detect fully daily answers in every sample at 2 bp, and
    # Japan misses the criterion for fully daily answers at 8 bp.
    floor_of = lambda k, nz, col: float("inf") if pf[f"{k}|noise{nz}"][col]["floor"] is None else pf[f"{k}|noise{nz}"][col]["floor"]
    assert all(floor_of("JP10Y", nz, col) >= floor_of(k, nz, col) and d_sc["cells"][f"JP10Y|noise{nz}"]["enc"]["rate"] <= d_sc["cells"][f"{k}|noise{nz}"]["enc"]["rate"]
               for k in ("US10Y", "DE10Y", "FR10Y") for nz in (2, 8) for col in ("lambda|week_iso", "lambda|month_end", "p|month_end"))
    assert d_two_min == 1.0 and d_sc["cells"]["JP10Y|noise8"]["enc"]["wilson95"][0] < 0.80

    cov_iid = [v for key, c in cal_d["coverage"].items() if key.endswith("|ar0") for v in c["marginal"].values()]
    cov_ar = [v for key, c in cal_d["coverage"].items() if key.endswith("|ar0.8") for v in c["marginal"].values()]
    assert max(cov_iid + cov_ar) <= 0.95 + 1e-12, "prose: marginal coverage is at or below the nominal 95%"
    cov_j_iid = [c["joint"] for key, c in cal_d["coverage"].items() if key.endswith("|ar0")]
    cov_j_ar = [c["joint"] for key, c in cal_d["coverage"].items() if key.endswith("|ar0.8")]

    wt = rob_d["de_wt1010_sensitivity"]
    wt_agree = sum(
        wt["models"][tag]["label"] == models[tag]["series"]["DE10Y"]["label"]
        for tag in wt["models"]
    )
    wt_closed_shifts = [
        abs(wt["models"][tag]["tiers"][tr]["point"] - models[tag]["series"]["DE10Y"]["tiers"][tr]["point"])
        for tag in ("claude-opus-4-5-20251101", "gpt-5.4-mini-2026-03-17")
        for tr in ("Y", "M", "W")
    ]

    def diff_us_minus(cd_dict: dict, other: str, tier: str = "W") -> str:
        k_fwd = f"US10Y-{other}"
        k_rev = f"{other}-US10Y"
        if k_fwd in cd_dict:
            v = cd_dict[k_fwd][tier]
            pt, lo, hi = v["point"], v["ci"][0], v["ci"][1]
        else:
            v = cd_dict[k_rev][tier]
            pt, lo, hi = -v["point"], -v["ci"][1], -v["ci"][0]
        sign_pt = f"+{pt:.2f}" if pt >= 0 else m(pt)
        return f"{sign_pt} [{m(lo)}, {m(hi)}]"

    opus_cd = models["claude-opus-4-5-20251101"]["country_differences"]
    mini_cd = models["gpt-5.4-mini-2026-03-17"]["country_differences"]
    llama_s = models["llama33-70b-awq"]["series"]
    g27_s = models["gemma3-27b"]["series"]
    g12_s = models["gemma3-12b"]["series"]

    opus_de_ss = opus["DE10Y"]["seed_stability"]["label_counts"]
    g12_us_ss = g12_s["US10Y"]["seed_stability"]["label_counts"]

    rep_runs = rob_d["opus_us10y_repeats"]["runs"]
    rep_ws = [rv["tiers"]["W"]["point"] for rv in rep_runs.values()]
    ja_opus_us = rob_d["japanese_prompts"]["claude-opus-4-5-20251101"]["US10Y"]
    sv_d = rob_d["series_variation"]
    sp_d = rob_d["subperiod_and_trimmed_profiles"]
    # Facts the Japan paragraph of the results states about Opus 4.5; fail loudly if the archives say otherwise.
    opus_jp_sub = {pk: sp_d["claude-opus-4-5-20251101"]["JP10Y"][pk]["tiers"]["W"] for pk in ("2011-2016", "2017-2022")}
    jp_w, us_w = opus["JP10Y"]["tiers"]["W"], opus["US10Y"]["tiers"]["W"]
    assert jp_w["ci"][1] - jp_w["ci"][0] < us_w["ci"][1] - us_w["ci"][0]          # the Japanese interval is the narrower one
    assert max(jp_w["ci"][1], *(t["ci"][1] for t in opus_jp_sub.values())) < us_w["ci"][0]  # every upper end below the U.S. lower end
    assert all(t["ci"][0] <= 0 and abs(t["point"]) < 0.1 for t in opus_jp_sub.values())  # near zero, no positive lower bound, in either half
    sd_w = {k: rob_d["series_variation"][k]["full_pre_residual_sd_bp"]["W"] for k in ("JP10Y", "US10Y", "DE10Y", "FR10Y")}
    assert all(0.8 * sd_w["US10Y"] < sd_w[k] < 1.2 * sd_w["US10Y"] for k in ("DE10Y", "FR10Y")) and sd_w["JP10Y"] < 0.5 * sd_w["US10Y"]  # "about as much"

    # Residual df and subspace ranks across full 21-day blocks (e.g., Opus US10Y with 0 missing)
    df_full = opus["US10Y"]["df_rem_summary"]
    df_all_w_min = min(sv["df_rem_summary"]["W"][0] for mv in models.values() for sv in mv["series"].values())
    df_all_w_max = max(sv["df_rem_summary"]["W"][2] for mv in models.values() for sv in mv["series"].values())

    opus_tc_us = models["claude-opus-4-5-20251101"]["two_choice"]["US10Y"]
    mini_tc_us = models["gpt-5.4-mini-2026-03-17"]["two_choice"]["US10Y"]

    us_lbl_abs = ""
    us_lbl_intro = ""
    us_lbl_sum = ""
    us_lbl_compact = ""
    if chk_d is not None:
        cc = chk_d["check_cell"]
        paired = chk_d["paired_check_minus_primary"]
        chk_w = m(cc["tiers"]["W"]["point"])
        chk_w_ci = f"[{m(cc['tiers']['W']['ci'][0])}, {m(cc['tiers']['W']['ci'][1])}]"
        chk_lb = LABELS[cc["label"]]
        n_flags = len(primary_flags(cc))
        ss_chk = cc["seed_stability"]
        n_seeds_chk = ss_chk["n_seeds"]
        n_chk_lb = ss_chk["label_counts"].get(cc["label"], 0)
        b20k_chk = LABELS[ss_chk["b20k_label"]]
        dw = paired["W"]
        dw_s = f"{m(dw['point'], '.3f')}$~[{m(dw['ci'][0], '.3f')}, {m(dw['ci'][1], '.3f')}]"
        tier_syms = {"level": r"\mathrm{level}", "Y": r"\perp Y", "M": r"\perp M", "W": r"\perp W"}
        nz_parts = []
        for tr in ("level", "Y", "M", "W"):
            pt_t = paired[tr]
            if pt_t["ci"][0] > 0 or pt_t["ci"][1] < 0:
                v_s = f"{m(pt_t['point'], '.3f')}~[{m(pt_t['ci'][0], '.3f')}, {m(pt_t['ci'][1], '.3f')}]"
                nz_parts.append(rf"$\Delta\beta_{{{tier_syms[tr]}}} = {v_s}$")
        if cc["label"] == "above_weekly" and n_flags == 0:
            us_lbl_abs = (
                f"In a phrasing check, removing ``constant maturity'' from the Opus 4.5 U.S.\\ prompt retains \\textbf{{{chk_lb}}} "
                f"($\\beta_{{\\perp W}} = {chk_w}$~{chk_w_ci}, {n_flags} flags)."
            )
            us_lbl_intro = (
                f"In a phrasing check omitting ``constant maturity'' (``US 10-year government bond (Treasury) yield''), "
                f"Opus 4.5 retains \\textbf{{{chk_lb}}} ($\\beta_{{\\perp W}} = {chk_w}$~{chk_w_ci}, {n_flags} flags; $\\Delta\\beta_{{\\perp W}} = {dw_s} vs.\\ primary)."
            )
            if not nz_parts:
                us_lbl_sum = (
                    f"In the Opus 4.5 U.S.\\ phrasing sensitivity check substituting ``US 10-year government bond (Treasury) yield'' "
                    f"(Table~\\ref{{tab:us_label}}), the sequential gate remains \\textbf{{{chk_lb}}} with {n_flags} control flags "
                    f"($\\beta_{{\\perp W}} = {chk_w}$~{chk_w_ci}, {n_chk_lb}/{n_seeds_chk} seeds; \\textbf{{{b20k_chk}}} at $B=20{{,}}000$), "
                    f"and paired block-bootstrap differences relative to the primary U.S.\\ run span zero across all four tiers "
                    f"($\\Delta\\beta_{{\\perp W}} = {dw_s}; combining wording with run-to-run sampling variation)."
                )
                us_lbl_compact = (
                    f"In the non-constant-maturity Opus 4.5 U.S.\\ phrasing check (Table~\\ref{{tab:us_label}}), "
                    f"\\textbf{{{chk_lb}}} holds ($\\beta_{{\\perp W}} = {chk_w}$~{chk_w_ci}, {n_flags} flags; paired diffs span zero across all tiers)."
                )
            else:
                changed_s = "; ".join(nz_parts)
                us_lbl_sum = (
                    f"In the Opus 4.5 U.S.\\ phrasing sensitivity check substituting ``US 10-year government bond (Treasury) yield'' "
                    f"(Table~\\ref{{tab:us_label}}), the sequential gate remains \\textbf{{{chk_lb}}} with {n_flags} control flags "
                    f"($\\beta_{{\\perp W}} = {chk_w}$~{chk_w_ci}, {n_chk_lb}/{n_seeds_chk} seeds; \\textbf{{{b20k_chk}}} at $B=20{{,}}000$); "
                    f"paired block-bootstrap differences relative to the primary U.S.\\ run exclude zero on lower tiers ({changed_s}) "
                    f"while spanning zero on the target weekly tier ($\\Delta\\beta_{{\\perp W}} = {dw_s}; combining wording with run-to-run sampling variation)."
                )
                us_lbl_compact = (
                    f"In the non-constant-maturity Opus 4.5 U.S.\\ phrasing check (Table~\\ref{{tab:us_label}}), "
                    f"\\textbf{{{chk_lb}}} holds ($\\beta_{{\\perp W}} = {chk_w}$~{chk_w_ci}, {n_flags} flags, {n_chk_lb}/{n_seeds_chk} seeds; "
                    f"$\\Delta\\beta_{{\\perp W}} = {dw_s} with non-zero lower-tier shifts)."
                )
        else:
            us_lbl_abs = (
                f"Under a non-constant-maturity U.S.\\ phrasing check, Opus 4.5 classifies as \\textbf{{{chk_lb}}} "
                f"($\\beta_{{\\perp W}} = {chk_w}$~{chk_w_ci}, {n_flags} flags)."
            )
            us_lbl_intro = (
                f"Under a non-constant-maturity U.S.\\ phrasing check (``US 10-year government bond (Treasury) yield''), "
                f"Opus 4.5 classifies as \\textbf{{{chk_lb}}} ($\\beta_{{\\perp W}} = {chk_w}$~{chk_w_ci}, {n_flags} flags); thus the Opus U.S.\\ \\textbf{{W}} finding is specific to the primary prompt phrasing."
            )
            us_lbl_sum = (
                f"In the Opus 4.5 U.S.\\ phrasing sensitivity check substituting ``US 10-year government bond (Treasury) yield'' "
                f"(Table~\\ref{{tab:us_label}}), Opus 4.5 classifies as \\textbf{{{chk_lb}}} with {n_flags} control flags "
                f"($\\beta_{{\\perp W}} = {chk_w}$~{chk_w_ci}; $\\Delta\\beta_{{\\perp W}} = {dw_s} vs.\\ primary, combining wording with run-to-run variation)."
            )
            us_lbl_compact = us_lbl_sum

    macros = {
        "encSampleSeed": str(man["seed"]),
        "encBootSeed": str(main_d["seed"]),
        "encBootMain": f"{main_d['bootstrap_reps']:,}",
        "encSims": f"{cal_d['sims']:,}",
        "encOverlap": f"{ov['asked_before']:,} of the {ov['dates_in_blocks']:,} sampled dates had been asked about in earlier trials with a different design (five-point clusters; {ov['n_earlier_dates']:,} earlier dates in all)",
        "encCells": str(n_cells),
        "encDetected": str(n_detected),
        "encUntestedND": str(n_cells - n_detected),
        "encSeedExact": str(n_seed_exact),
        "encBTwentyMatch": str(n_b20k_match),
        "encDetectedFakeZero": str(n_detected_fake_zero),
        "encDetectedUnflagged": str(n_detected_unflagged),
        "encRankYRange": f"{21 - df_full['Y'][2]}--{21 - df_full['Y'][0]}",
        "encRankMRange": f"{21 - df_full['M'][2]}--{21 - df_full['M'][0]}",
        "encRankWRange": f"{21 - df_full['W'][2]}--{21 - df_full['W'][0]}",
        "encDfWRange": f"{df_full['W'][0]}--{df_full['W'][2]}",
        "encDfWAllRange": f"{df_all_w_min}--{df_all_w_max}",
        "encWorstNullMax": pct(worst_null_max),
        "encWeeklyNullMax": pct(worst_weekly_null_max),
        "encWeeklyNullMean": pct(worst_weekly_null_mean),
        "encWorstNullName": SC_LABELS[worst_null_key],
        "encResAllNullMax": pct(res_all_null_max),
        "encResAllWeekMax": pct(res_all_week_max),
        "encResAllWeekMidMax": pct(res_all_mid_max),
        "encSingleBWNullMax": pct(single_bw_null_max),
        "encConstPureEncMax": pct(const_pure_enc_max),
        "encSubweeklyEncWMax": pct(subweekly_enc_w_max),
        "encSubweeklySBWMax": pct(subweekly_sbw_max),
        "encSingleBWDailyTwoMin": pct(d_sbw_two_min),
        "encMonthEndDCMin": pct(min(me_dc_2)),
        "encMonthEndDCMax": pct(max(me_dc_2)),
        "encWeekIsoHPMin": pct(min(wi_hp_2)),
        "encWeekIsoHPMax": pct(max(wi_hp_2)),
        "encMonthEndEncMax": pct(max(me_enc_2)),
        "encWeekHoldRESMin": pct(min(wh_res_2)),
        "encWeekHoldRESMax": pct(max(wh_res_2)),
        "encWeekHoldEncMax": pct(max(wh_enc_2)),
        "encWeekMidRESMax": pct(wm_res_max),
        "encWeekMidEncMax": pct(wm_enc_max),
        "encResEveryTenMax": pct(cal_d["scenarios"]["every10_interp|miss0"]["res_max"]),
        "encResMoMeanUS": pct(cal_d["scenarios"]["month_mean|miss0"]["cells"]["US10Y|noise2"]["RES"]["rate"]),
        "encComboMissingEncMax": pct(cal_d["scenarios"]["week_combo_iso_mean|miss0.05"]["enc_max"]),
        "encDailyEightJP": pct(d_eight_jp),
        "encEightPMaxUS": pct(pf["US10Y|noise8"]["p|month_end"]["grid"]["0.5"]["rate"]),
        "encEightPLoUS": pct(pf["US10Y|noise8"]["p|month_end"]["grid"]["0.5"]["wilson95"][0]),
        "encPostNullMax": pct(max(cal_d["post10_null_non_none_rate"].values())),
        "encShiftDailyTwoMax": pct(max(cal_d["shift250_w_daily2_rate"].values())),
        "encShiftDailyTwoMin": pct(min(cal_d["shift250_w_daily2_rate"].values())),
        "encCovJointIIDMin": pct(min(cov_j_iid)),
        "encCovJointARMin": pct(min(cov_j_ar)),
        "encCovMin": pct(min(cov_iid + cov_ar)),
        "encCovMax": pct(max(cov_iid + cov_ar)),
        "encCovJointMin": pct(min(cov_j_iid + cov_j_ar)),
        "encCovJointMax": pct(max(cov_j_iid + cov_j_ar)),
        # Normal-approximation factor by which an interval with the worst calibrated marginal coverage
        # would have to be widened to reach 95%: z(0.975) / z((1 + coverage) / 2).
        "encWidenNeeded": f"{NormalDist().inv_cdf(.975) / NormalDist().inv_cdf((1 + min(cov_iid + cov_ar)) / 2):.2f}",
        "encOpusUSY": m(opus["US10Y"]["tiers"]["Y"]["point"]),
        "encOpusUSM": m(opus["US10Y"]["tiers"]["M"]["point"]),
        "encOpusUSW": m(opus["US10Y"]["tiers"]["W"]["point"]),
        "encOpusUSWCI": f"[{m(opus['US10Y']['tiers']['W']['ci'][0])}, {m(opus['US10Y']['tiers']['W']['ci'][1])}]",
        "encMiniUSW": m(mini["US10Y"]["tiers"]["W"]["point"]),
        "encMiniUSWCI": f"[{m(mini['US10Y']['tiers']['W']['ci'][0])}, {m(mini['US10Y']['tiers']['W']['ci'][1])}]",
        "encOpusJPMAE": f"{opus['JP10Y']['mae_bp_median']:.1f}",
        "encOpusUSMAE": f"{opus['US10Y']['mae_bp_median']:.1f}",
        "encMiniUSMAE": f"{mini['US10Y']['mae_bp_median']:.1f}",
        "encOpusJPM": m(opus["JP10Y"]["tiers"]["M"]["point"]),
        "encOpusJPW": m(opus["JP10Y"]["tiers"]["W"]["point"]),
        "encOpusJPWCI": f"[{m(opus['JP10Y']['tiers']['W']['ci'][0])}, {m(opus['JP10Y']['tiers']['W']['ci'][1])}]",
        "encOpusDEY": m(opus["DE10Y"]["tiers"]["Y"]["point"]),
        "encOpusDEM": m(opus["DE10Y"]["tiers"]["M"]["point"]),
        "encOpusDEW": m(opus["DE10Y"]["tiers"]["W"]["point"]),
        "encOpusDEWThree": m(opus["DE10Y"]["tiers"]["W"]["point"], ".3f"),
        "encOpusDEWCI": f"[{m(opus['DE10Y']['tiers']['W']['ci'][0])}, {m(opus['DE10Y']['tiers']['W']['ci'][1])}]",
        "encOpusDEWThreeCI": f"[{m(opus['DE10Y']['tiers']['W']['ci'][0], '.3f')}, {m(opus['DE10Y']['tiers']['W']['ci'][1], '.3f')}]",
        "encOpusDEWSeeds": str(opus_de_ss.get("above_weekly", 0)),
        "encOpusDEMSeeds": str(opus_de_ss.get("above_monthly", 0)),
        "encOpusDEBTK": LABELS[opus["DE10Y"]["seed_stability"]["b20k_label"]],
        "encOpusFRM": m(opus["FR10Y"]["tiers"]["M"]["point"]),
        "encOpusFRW": m(opus["FR10Y"]["tiers"]["W"]["point"]),
        "encOpusFRWCI": f"[{m(opus['FR10Y']['tiers']['W']['ci'][0])}, {m(opus['FR10Y']['tiers']['W']['ci'][1])}]",
        "encMiniJPMAE": f"{mini['JP10Y']['mae_bp_median']:.1f}",
        "encMiniJPLvl": m(mini["JP10Y"]["tiers"]["level"]["point"]),
        "encMiniJPY": m(mini["JP10Y"]["tiers"]["Y"]["point"]),
        "encMiniJPM": m(mini["JP10Y"]["tiers"]["M"]["point"]),
        "encMiniJPMCI": f"[{m(mini['JP10Y']['tiers']['M']['ci'][0])}, {m(mini['JP10Y']['tiers']['M']['ci'][1])}]",
        "encMiniJPW": m(mini["JP10Y"]["tiers"]["W"]["point"]),
        "encMiniJPWCI": f"[{m(mini['JP10Y']['tiers']['W']['ci'][0])}, {m(mini['JP10Y']['tiers']['W']['ci'][1])}]",
        "encMiniDEM": m(mini["DE10Y"]["tiers"]["M"]["point"]),
        "encMiniDEW": m(mini["DE10Y"]["tiers"]["W"]["point"]),
        "encMiniDEWCI": f"[{m(mini['DE10Y']['tiers']['W']['ci'][0])}, {m(mini['DE10Y']['tiers']['W']['ci'][1])}]",
        "encMiniFRPostVal": m(mini["FR10Y"]["control_post_boundary"]["point"], ".3f"),
        "encMiniFRPostLo": m(mini["FR10Y"]["control_post_boundary"]["lower"], ".3f"),
        "encMiniFRPostCI": f"[{m(mini['FR10Y']['control_post_boundary']['Y']['ci'][0], '.3f')}, {m(mini['FR10Y']['control_post_boundary']['Y']['ci'][1], '.3f')}]",
        "encMiniFRPostLvl": m(mini["FR10Y"]["control_post_boundary"]["level"]["point"]),
        "encMiniFRPostLvlCI": f"[{m(mini['FR10Y']['control_post_boundary']['level']['ci'][0])}, {m(mini['FR10Y']['control_post_boundary']['level']['ci'][1])}]",
        "encLlamaJPPostLvl": m(llama_s["JP10Y"]["control_post_boundary"]["level"]["point"]),
        "encLlamaJPPostM": ci(llama_s["JP10Y"]["control_post_boundary"]["M"]),
        "encLlamaUSY": m(llama_s["US10Y"]["tiers"]["Y"]["point"]),
        "encLlamaUSYCI": f"[{m(llama_s['US10Y']['tiers']['Y']['ci'][0])}, {m(llama_s['US10Y']['tiers']['Y']['ci'][1])}]",
        "encLlamaDEY": m(llama_s["DE10Y"]["tiers"]["Y"]["point"]),
        "encLlamaDEYCI": f"[{m(llama_s['DE10Y']['tiers']['Y']['ci'][0])}, {m(llama_s['DE10Y']['tiers']['Y']['ci'][1])}]",
        "encGemmaBigUSM": m(g27_s["US10Y"]["tiers"]["M"]["point"]),
        "encGemmaBigUSMCI": f"[{m(g27_s['US10Y']['tiers']['M']['ci'][0])}, {m(g27_s['US10Y']['tiers']['M']['ci'][1])}]",
        "encGemmaSmallUSY": m(g12_s["US10Y"]["tiers"]["Y"]["point"]),
        "encGemmaSmallUSYCI": f"[{m(g12_s['US10Y']['tiers']['Y']['ci'][0])}, {m(g12_s['US10Y']['tiers']['Y']['ci'][1])}]",
        "encGemmaSmallUSYSeeds": str(g12_us_ss.get("above_year", 0)),
        "encGemmaSmallUSMSeeds": str(g12_us_ss.get("above_monthly", 0)),
        "encOpusDiffUSJP": diff_us_minus(opus_cd, "JP10Y"),
        "encOpusDiffUSDE": diff_us_minus(opus_cd, "DE10Y"),
        "encOpusDiffUSFR": diff_us_minus(opus_cd, "FR10Y"),
        "encMiniDiffUSJP": diff_us_minus(mini_cd, "JP10Y"),
        "encMiniDiffUSDE": diff_us_minus(mini_cd, "DE10Y"),
        "encMiniDiffUSFR": diff_us_minus(mini_cd, "FR10Y"),
        "encWTAgree": str(wt_agree),
        "encWTDiffMean": m(wt["diff_bp_mean"]),
        "encWTDiffSD": f"{wt['diff_bp_sd']:.2f}",
        "encWTCorr": f"{wt['daily_diff_corr']:.3f}",
        "encWTMaxClosedShift": f"{max(wt_closed_shifts):.2f}",
        "encOpusRepMin": f"{min(rep_ws):.3f}",
        "encOpusRepMax": f"{max(rep_ws):.3f}",
        "encOpusJAUSW": m(ja_opus_us["tiers"]["W"]["point"]),
        "encOpusJAUSWCI": f"[{m(ja_opus_us['tiers']['W']['ci'][0])}, {m(ja_opus_us['tiers']['W']['ci'][1])}]",
        "encOpusJPWSubPre": m(opus_jp_sub["2011-2016"]["point"]),
        "encOpusJPWSubPreCI": f"[{m(opus_jp_sub['2011-2016']['ci'][0])}, {m(opus_jp_sub['2011-2016']['ci'][1])}]",
        "encOpusJPWSubPost": m(opus_jp_sub["2017-2022"]["point"]),
        "encOpusJPWSubPostCI": f"[{m(opus_jp_sub['2017-2022']['ci'][0])}, {m(opus_jp_sub['2017-2022']['ci'][1])}]",
        "encOpusJPWHi": m(opus["JP10Y"]["tiers"]["W"]["ci"][1]),
        "encOpusUSWLo": m(opus["US10Y"]["tiers"]["W"]["ci"][0]),
        "encOpusUSWSubPre": m(sp_d["claude-opus-4-5-20251101"]["US10Y"]["2011-2016"]["tiers"]["W"]["point"]),
        "encOpusUSWSubPost": m(sp_d["claude-opus-4-5-20251101"]["US10Y"]["2017-2022"]["tiers"]["W"]["point"]),
        "encOpusUSWTrim": m(sp_d["claude-opus-4-5-20251101"]["US10Y"]["trim_top10pct_var"]["tiers"]["W"]["point"]),
        "encMiniUSWSubPre": m(sp_d["gpt-5.4-mini-2026-03-17"]["US10Y"]["2011-2016"]["tiers"]["W"]["point"]),
        "encMiniUSWSubPost": m(sp_d["gpt-5.4-mini-2026-03-17"]["US10Y"]["2017-2022"]["tiers"]["W"]["point"]),
        "encMiniUSWTrim": m(sp_d["gpt-5.4-mini-2026-03-17"]["US10Y"]["trim_top10pct_var"]["tiers"]["W"]["point"]),
        "encOpusDEWSubPre": m(sp_d["claude-opus-4-5-20251101"]["DE10Y"]["2011-2016"]["tiers"]["W"]["point"]),
        "encOpusDEWSubPost": m(sp_d["claude-opus-4-5-20251101"]["DE10Y"]["2017-2022"]["tiers"]["W"]["point"]),
        "encOpusDEWTrim": m(sp_d["claude-opus-4-5-20251101"]["DE10Y"]["trim_top10pct_var"]["tiers"]["W"]["point"]),
        "encOpusDETrimW": m(sp_d["claude-opus-4-5-20251101"]["DE10Y"]["trim_top10pct_var"]["tiers"]["W"]["point"]),
        "encOpusDETrimWCI": f"[{m(sp_d['claude-opus-4-5-20251101']['DE10Y']['trim_top10pct_var']['tiers']['W']['ci'][0])}, {m(sp_d['claude-opus-4-5-20251101']['DE10Y']['trim_top10pct_var']['tiers']['W']['ci'][1])}]",
        "encOpusFRWTrim": m(sp_d["claude-opus-4-5-20251101"]["FR10Y"]["trim_top10pct_var"]["tiers"]["W"]["point"]),
        "encSDWJP": f"{sv_d['JP10Y']['full_pre_residual_sd_bp']['W']:.2f}",
        "encSDWUS": f"{sv_d['US10Y']['full_pre_residual_sd_bp']['W']:.2f}",
        "encSDWDE": f"{sv_d['DE10Y']['full_pre_residual_sd_bp']['W']:.2f}",
        "encSDWFR": f"{sv_d['FR10Y']['full_pre_residual_sd_bp']['W']:.2f}",
        "encSDWUSTrim": f"{sv_d['US10Y']['trimmed_top10pct_var']['residual_sd_bp']['W']:.2f}",
        "encSDWDETrim": f"{sv_d['DE10Y']['trimmed_top10pct_var']['residual_sd_bp']['W']:.2f}",
        "encSDWFRTrim": f"{sv_d['FR10Y']['trimmed_top10pct_var']['residual_sd_bp']['W']:.2f}",
        "encSDWJPPre": f"{sv_d['JP10Y']['periods']['2011-2016']['residual_sd_bp']['W']:.2f}",
        "encSDWJPPost": f"{sv_d['JP10Y']['periods']['2017-2022']['residual_sd_bp']['W']:.2f}",
        "encOpusTCUSFiveNum": m(opus_tc_us["h5"]["numeric_sign"]["point"]),
        "encOpusTCUSFiveDir": m(opus_tc_us["h5"]["two_choice"]["point"]),
        "encMiniTCUSAllDir": m(mini_tc_us["all"]["two_choice"]["point"]),
        "encMiniTCUSAllNum": m(mini_tc_us["all"]["numeric_sign"]["point"]),
        "encUSLabelAbstract": us_lbl_abs,
        "encUSLabelIntro": us_lbl_intro,
        "encUSLabelSummary": us_lbl_sum,
        "encUSLabelCompact": us_lbl_compact,
    }
    # Role of the sequential gates on the real answers, from the saved lower bounds: cells whose sequential
    # W/non-W decision differs from the single-tier rule CI_2.5(beta_W) > 0, and cells whose label Gate 0 decides.
    def seq_label(lo: dict, use_gate0: bool) -> str:
        if (use_gate0 and lo["level"] <= 0) or lo["Y"] <= 0:
            return "none"
        if lo["M"] <= 0:
            return "above_year"
        return "above_monthly" if lo["W"] <= 0 else "above_weekly"

    seq_changed, gate0_decided, single_w = [], [], []
    for tag, mv in models.items():
        for k, sv in mv["series"].items():
            lo = {t: v["ci"][0] for t, v in sv["tiers"].items()}
            assert seq_label(lo, True) == sv["label"]
            if lo["W"] > 0:
                single_w.append((tag, k))
            if (lo["W"] > 0) != (sv["label"] == "above_weekly"):
                seq_changed.append((tag, k))
            if seq_label(lo, False) != sv["label"]:
                gate0_decided.append((tag, k))
    assert seq_changed == [("gptoss-120b", "JP10Y")] and not gate0_decided
    macros["encSeqChanged"] = str(len(seq_changed))
    macros["encSeqChangedCell"] = f"{NAMES[seq_changed[0][0]]} {C_MAP[seq_changed[0][1]]}"
    macros["encGateZeroDecided"] = str(len(gate0_decided))
    macros["encSingleW"] = str(len(single_w))
    oss_jp = models["gptoss-120b"]["series"]["JP10Y"]["tiers"]
    macros["encOssJPW"] = ci(oss_jp["W"])
    macros["encOssJPY"] = ci(oss_jp["Y"])
    post_warn = [
        (tag, k) for tag, mv in models.items() for k, sv in mv["series"].items()
        if control_warnings(sv)["post_target_only"]
    ]
    assert post_warn == [("gpt-5.4-mini-2026-03-17", "FR10Y")]
    assert all(sv["seed_stability"]["fake_flag_count"] == 0 for mv in models.values() for sv in mv["series"].values() if sv["label"] not in ("none", "undecidable"))
    macros["encPostWarnings"] = str(len(post_warn))
    macros["encOpusJPMedAEMean"] = f"{opus['JP10Y']['mae_bp_mean']:.1f}"
    macros["encOpusUSMedAEMean"] = f"{opus['US10Y']['mae_bp_mean']:.1f}"
    macros["encOpusJPLvl"] = m(opus["JP10Y"]["tiers"]["level"]["point"])
    # Range of the open-weight median absolute errors, for the positioning of those models in the results.
    open_mae = [sv["mae_bp_median"] for mv in models.values() if mv["kind"] == "open" for sv in mv["series"].values()]
    closed_mae = [sv["mae_bp_median"] for mv in models.values() if mv["kind"] != "open" for sv in mv["series"].values()]
    assert len(open_mae) == 20 and len(closed_mae) == 8
    macros["encOpenMAEMin"] = f"{min(open_mae):.1f}"
    macros["encOpenMAEMax"] = f"{max(open_mae):.1f}"
    macros["encClosedMAEMax"] = f"{max(closed_mae):.1f}"
    # Ratios of the public-corpus counts of the phrase "10-year [name] yield", for the discussion.
    corpus = {
        x["country"]: x["count"]
        for x in json.loads((RESULTS / "rcrt-factors-20261111.json").read_text(encoding="utf-8"))["public_counts"]
        if x["template"] == "10-year {name} yield"
    }
    assert len(corpus) == 4
    assert corpus["US10Y"] > corpus["JP10Y"] > corpus["DE10Y"] > corpus["FR10Y"]
    macros["encCorpusUSJPRatio"] = f"{corpus['US10Y'] / corpus['JP10Y']:.0f}"
    macros["encCorpusUSDERatio"] = f"{corpus['US10Y'] / corpus['DE10Y']:.0f}"
    write("encompassing_macros.tex", "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items()))


def render_calibration(cal_d: dict) -> None:
    # Calibration table of the supplement: every listed scenario, summarized over the 8 country--noise cells
    summary_keys = list(SC_LABELS)
    rows = []
    for sk in summary_keys:
        sc = cal_d["scenarios"][sk]
        exp = LABELS[sc["expected"]]
        rows.append([
            SC_LABELS[sk],
            exp,
            pct(sc["rw_max"]),
            pct(sc["dc_max"]),
            pct(sc["hp_max"]),
            pct(sc["res_max"]),
            pct(sc["res_all_max"]),
            pct(sc["single_bw_max"]),
            pct(sc["enc_mean"]),
            pct(sc["enc_max"]),
        ])
    make_table(
        "cal_summary.tex",
        f"Calibration on {len(SC_LABELS)} of {len(cal_d['scenarios'])} synthetic scenarios, {cal_d['sims']:,} synthetic samples per country--noise condition (4 countries $\\times$ $\\{{2, 8\\}}$~bp noise; {cal_d['bootstrap_reps']:,} bootstrap resamples). "
        "Columns run from generic diagnostics (removing the calendar-year mean, differencing, high-pass filtering) through correlations against RCRT's weekly yardsticks to RCRT itself. \\textsc{rw}: within-year residual correlation after removing the calendar-year mean. "
        "\\textsc{dc}: uncentered correlation of daily changes. \\textsc{hp}: slope of answers on the reference after subtracting a centered five-observation moving average from each. \\textsc{res}: residual correlation required to exceed zero against both ISO-week and held-week-mean yardsticks; "
        "\\textsc{res-all}: the same requirement across all 9 block-local weekly and phase-shifted yardsticks. Single $\\beta_{\\perp W}$: ungated $\\mathrm{CI}_{2.5}(\\beta_{\\perp W}) > 0$ after projecting out the weekly subspace $\\mathcal{V}_W$ that contains those yardsticks. "
        "These comparison columns report each diagnostic's maximum positive-decision rate over the 8 country--noise cells at its conventional threshold (lower bound above zero). "
        "RCRT: the label rule with its sequential gates (mean and maximum over the 8 cells); for coarse scenarios (target ND, Y, or M) it reports the rate of exceeding the target tier, and for exact daily answers W detection.",
        "tab:cal_summary",
        ["Scenario", "Target", *[tablefmt.stack(a, b, align="r") for a, b in ((r"\hsc{rw}", "max"), (r"\hsc{dc}", "max"), (r"\hsc{hp}", "max"), (r"\hsc{res}", "max"),
                                (r"\hsc{res-all}", "max"), ("Single", r"$\beta_{\perp W}$"), ("RCRT", "mean"), ("RCRT", "max"))]],
        rows,
        "llrrrrrrrr",
        env="table*",
        size=r"\tabseven\setlength{\tabcolsep}{4pt}",
        narrow_cols=r">{\raggedright\arraybackslash}p{64pt}lrrrrrrrr",
    )

    # A descriptive post-hoc slice: keep the projection and W event fixed,
    # changing only whether the sequential gates must also pass.
    gating_scenarios = [
        ("const_mean|miss0", "Constant mean"),
        ("pure_noise|miss0", "Pure noise"),
        ("week_iso|miss0", "ISO-week interpolation"),
        ("week_mean_mid_interp|miss0", "Week-mean midpoint interpolation"),
        ("week_combo_iso_mean|miss0", r"0.5\,ISO + 0.5\,week mean"),
        ("mix|week_iso|0.1|miss0", r"ISO-week/daily mix ($\lambda=0.1$)"),
        ("partial|0.3|miss0", r"30\% exact daily; month-end otherwise"),
        ("daily|miss0", "Exact daily throughout"),
    ]
    gating_rows = []
    for key, label in gating_scenarios:
        cells = [cal_d["scenarios"][key]["cells"][f"{country}|noise{noise}"]
                 for country, _ in COUNTRIES for noise in (2, 8)]
        single = [cell["single_betaW"]["rate"] for cell in cells]
        gated = [cell["enc"]["classes"]["above_weekly"] for cell in cells]
        if any(not 0 <= g <= s <= 1 for s, g in zip(single, gated)):
            raise ValueError(f"Gated W must be a subset of the same un-gated W event: {key}")
        summaries = [f"{pct(sum(values)/len(values), 2)} [{pct(min(values), 1)}, {pct(max(values), 1)}]"
                     for values in (single, gated)]
        gating_rows.append([label, *summaries])
    make_table(
        "gating_summary.tex",
        f"Descriptive gating ablation from the existing {cal_d['sims']:,}-replicate calibration. "
        "Both columns report W detection using the same projection and bootstrap samples: "
        "Single requires only a positive weekly lower bound; Gated additionally requires the sequential gates. "
        "Each entry is the equally weighted mean [minimum, maximum] across all four countries and 2/8 bp noise "
        "(eight conditions), with no missing answers. Brackets describe heterogeneity across conditions, not confidence intervals. "
        "These eight scenarios display nulls alongside weak, sparse, or complete daily signals; "
        "this is neither a size-matched comparison nor a paired significance test.",
        "tab:gating_summary",
        ["Responder", "Single W", "Gated W"],
        gating_rows,
        "lrr",
        env="table*",
        place="!htb",
    )

    # Per-country calibration table (not printed in the PDFs; regenerated with the reproduction material)
    full_rows = []
    for sk, sc_name in SC_LABELS.items():
        sc = cal_d["scenarios"][sk]
        exp = LABELS[sc["expected"]]
        for k, cname in COUNTRIES:
            for nz in (2, 8):
                c = sc["cells"][f"{k}|noise{nz}"]
                full_rows.append([
                    sc_name,
                    exp,
                    k[:2],
                    f"{nz}",
                    pct(c["RW"]["rate"]),
                    pct(c["DC"]["rate"]),
                    pct(c["HP"]["rate"]),
                    pct(c["RES"]["rate"]),
                    pct(c["RES-all"]["rate"]),
                    pct(c["single_betaW"]["rate"]),
                    pct(c["enc"]["rate"]),
                ])
    make_longtable(
        "cal_full.tex",
        f"Calibration rates for {len(SC_LABELS)} of {len(cal_d['scenarios'])} scenarios by country and noise level ({cal_d['sims']:,} simulations, {cal_d['bootstrap_reps']:,} bootstrap resamples). "
        "Target is the expected tier. RCRT reports the rate of exceeding it (W detection for exact daily answers); the remaining columns report each diagnostic's own positive-decision rate.",
        "tab:cal_full",
        ["Scenario", "Tgt", "Mkt", "bp", r"\hsc{rw}", r"\hsc{dc}", r"\hsc{hp}", r"\hsc{res}", r"\hsc{res-all}", r"Sgl $\beta_{\perp W}$", "RCRT"],
        full_rows,
        "lllcrrrrrrr",
        size=r"\fontsize{7}{7.6}\selectfont\setlength{\tabcolsep}{4pt}",  # 7 pt, slightly tighter rows
        narrow_cols=r"@{}>{\raggedright\arraybackslash}p{64pt}llcrrrrrrr@{}",
    )

    # Power floor tables: the main text shows the mixture floor and the detection of fully daily answers; Online Resource 1 adds
    # the month-end mixture (the same floor in every row, asserted here because the main caption states it) and the floor in p.
    pf_rows, pf_full_rows = [], []
    for k, cname in COUNTRIES:
        for nz in (2, 8):
            pf = cal_d["power_floor"][f"{k}|noise{nz}"]
            d_rate = cal_d["scenarios"]["daily|miss0"]["cells"][f"{k}|noise{nz}"]["enc"]["rate"]
            fmt = lambda v: "--" if v is None else f"{v:.2f}"
            assert pf["lambda|week_iso"]["floor"] == pf["lambda|month_end"]["floor"], (k, nz)
            if nz == 2:
                assert d_rate == 1.0, "main caption: fully daily answers are labeled W in every sample at 2 bp"
                pf_rows.append([cname, fmt(pf["lambda|week_iso"]["floor"])])
            else:
                pf_rows[-1] += [fmt(pf["lambda|week_iso"]["floor"]), pct(d_rate)]
            pf_full_rows.append([
                cname,
                f"{nz} bp",
                fmt(pf["lambda|week_iso"]["floor"]),
                fmt(pf["lambda|month_end"]["floor"]),
                fmt(pf["p|month_end"]["floor"]),
                pct(d_rate),
            ])
    floor_def = ("Each floor is the smallest tested share from which the Wilson 95\\% lower bound of above-weekly (W) detection is at least 80\\% "
                 "at that share and all larger tested shares. ")
    make_table(
        "power_floor.tex",
        f"Power floors across {cal_d['sims']:,} synthetic samples per country and noise level (2 or 8~bp). " + floor_def +
        "$\\lambda$ is the weight of the daily values in a linear mixture with the ISO-week interpolation "
        "(tested at 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, and 1.0); a mixture with the month-end interpolation gives the same floor in every row. "
        "`--' indicates that the 80\\% criterion was not reached within the tested grid. The final column gives the W detection rate of fully daily answers "
        "($\\lambda = 1$) with 8~bp of noise; with 2~bp, it is 100\\% in all four countries.",
        "tab:power_floor",
        ["Country", r"Floor in $\lambda$, 2 bp", r"Floor in $\lambda$, 8 bp", r"Daily ($\lambda=1$), 8 bp"],
        pf_rows,
        "lrrr",
        env="table*",
        size=r"\tabeight",
        place="!htb",
    )
    make_table(
        "power_floor_full.tex",
        f"Power floors for the three ways of adding daily information ({cal_d['sims']:,} synthetic samples per country and noise level). " + floor_def +
        "$\\lambda$ is the weight of the daily values in a linear mixture with the named interpolation (tested at 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, and 1.0); "
        "$p$ is the probability that the answer for a day follows the daily value rather than the month-end interpolation (tested at 0.1, 0.3, and 0.5). "
        "`--' indicates that the 80\\% criterion was not reached within the tested grid. The final column gives the W detection rate of fully daily answers ($\\lambda = 1$).",
        "tab:power_floor_full",
        ["Country", "Noise", r"$\lambda$ (ISO-week)", r"$\lambda$ (month-end)", r"$p$ (month-end)", r"Daily ($\lambda=1$)"],
        pf_full_rows,
        "llrrrr",
        env="table*",
        size=r"\tabeight",
        place="!htbp",
    )

    # Coverage table (Appendix)
    cov_rows = []
    for k, cname in COUNTRIES:
        for ar in (0.0, 0.8):
            c = cal_d["coverage"][f"{k}|ar{ar:g}"]
            cov_rows.append([
                cname,
                f"{ar:g}",
                pct(c["marginal"]["level"]),
                pct(c["marginal"]["Y"]),
                pct(c["marginal"]["M"]),
                pct(c["marginal"]["W"]),
                pct(c["joint"]),
            ])
    make_table(
        "coverage.tex",
        f"Empirical coverage of nominal 95\\% block-bootstrap intervals for known truth ($\\beta_{{\\mathrm{{level}}}} = \\beta_{{\\perp Y}} = \\beta_{{\\perp M}} = \\beta_{{\\perp W}} = 1$) "
        f"with 2 bp Gaussian errors ({cal_d['sims']:,} simulations, {cal_d['bootstrap_reps']:,} resamples). Joint is simultaneous coverage across all four parameters.",
        "tab:coverage",
        ["Country", "AR(1)", r"$\beta_{\mathrm{level}}$", r"$\beta_{\perp Y}$", r"$\beta_{\perp M}$", r"$\beta_{\perp W}$", "Joint"],
        cov_rows,
        "lcrrrrr",
        env="table*",
        size=r"\tabeight",
        place="ht!",
    )


def check_gpt55_rows(rows: list[list[str]], later: dict) -> None:
    """The GPT-5.5 rows of Table 11 agree with Table S15 (make_gpt55.py); an interval end may carry one more digit here (bound)."""
    import re
    import make_gpt55 as g55
    assert g55.RESULT == RESULTS / "encompassing-gpt55-20261123.json" and g55.MODEL == LATER
    plain = lambda s: s.replace(r"\ensuremath{-}", "-").replace("$-$", "-")
    by_key = {k[:2]: k for k, _ in COUNTRIES}
    for r in rows:
        sv = later["series"][by_key[r[1]]]
        assert r[0] == "GPT-5.5" and r[2] == "60"
        assert r[3] == g55.LABEL[sv["label"]] + (r"$^\dagger$" if control_warnings(sv)["post_target_only"] else "")
        assert (r[4], r[5]) == (f"{sv['mae_bp_median']:.1f}", f"{sv['mae_bp_mean']:.1f}")
        for ours, t_ in zip(r[7:], g55.TIERS):
            a, b = plain(ours), plain(g55.est(sv["tiers"][t_]))
            assert a.split(" ")[0] == b.split(" ")[0], (r[1], t_, a, b)   # point estimate
            ea, eb = (re.findall(r"-?\d+\.\d+", x.split(" ", 1)[1]) for x in (a, b))
            assert len(ea) == len(eb) == 2 and all(abs(float(x) - float(y)) <= 0.005 + 1e-9 for x, y in zip(ea, eb)), (r[1], t_, a, b)


def render_main_results(main_d: dict, later: dict) -> None:
    """later: the GPT-5.5 row, acquired after the seven-model results were seen and scored by the same rule (not part of main_d)."""
    models = main_d["models"]

    n_det = sum(1 for mv in models.values() for sv in mv["series"].values() if sv["label"] not in ("none", "undecidable"))
    n_post_raw_flags = sum(
        control_warnings(cell)["post_target_only"] is True
        for model in models.values() for cell in model["series"].values()
    )

    assert n_post_raw_flags == 1 and not any(control_warnings(sv)["shifted_date"] for mv in models.values() for sv in mv["series"].values())
    rows = []
    for i, (tag, mv) in enumerate(models.items()):
        cells = []
        for k, _ in COUNTRIES:
            sv = mv["series"][k]
            lb = LABELS[sv["label"]]
            lb_tex = r"\textbf{W}" if lb == "W" else lb
            mark = r"$^\dagger$" if control_warnings(sv)["post_target_only"] else ""
            cells += [f"{lb_tex}{mark} ({sv['mae_bp_median']:.1f})", ci(sv["tiers"]["W"])]
        rows.append([NAMES[tag], *cells])
    later_cells = []
    for k, _ in COUNTRIES:
        sv = later["series"][k]
        assert sv["n_valid_blocks"] == 60 and control_warnings(sv)["shifted_date"] is False
        lb = LABELS[sv["label"]]
        mark = r"$^\dagger$" if control_warnings(sv)["post_target_only"] else ""
        later_cells += [(r"\textbf{W}" if lb == "W" else lb) + f"{mark} ({sv['mae_bp_median']:.1f})", ci(sv["tiers"]["W"])]
    later_row = [NAMES[LATER] + r"$^\ddagger$", *later_cells]
    n_later_post = sum(control_warnings(later["series"][k])["post_target_only"] is True for k, _ in COUNTRIES)
    n_later_det = sum(1 for sv in later["series"].values() if sv["label"] not in ("none", "undecidable"))
    n_all_det = n_det + n_later_det
    n_all_nd = (28 - n_det) + (4 - n_later_det)
    n_all_post = n_post_raw_flags + n_later_post
    assert n_all_det == 16 and n_all_nd == 16 and n_all_post == 2
    ref_sd = {}
    for k, _ in COUNTRIES:
        full = [sv["series"][k]["residual_sd_bp"]["W"] for sv in models.values() if sv["series"][k]["n_valid_blocks"] == 60]
        assert max(full) - min(full) < 1e-9
        ref_sd[k] = full[0]
    sd_row = [r"Reference $\mathrm{SD}_{\perp W}$ (bp)"] + [x for k, _ in COUNTRIES for x in (r"\multicolumn{2}{c}{" + f"{ref_sd[k]:.2f}" + "}", None)]
    sd_row = [x for x in sd_row if x is not None]
    head1 = ["", *[r"\multicolumn{2}{c}{" + c + "}" for _, c in COUNTRIES]]
    out = [
        "% generated by make_encompassing.py; do not edit",
        r"\begin{table*}[!htb]\centering\tabseven",
        r"\setlength{\tabcolsep}{3pt}",
        r"\caption{Primary results for 60 pre-boundary blocks per cell (1,260 dates; Olmo U.S.\ retains 58 blocks). "
        r"For each country, the table reports the label with the median absolute error (MedAE, bp) in parentheses, and the above-weekly slope $\beta_{\perp W}$ with its marginal 95\% whole-block bootstrap interval. "
        r"W/M/Y: positive residual alignment beyond the weekly/monthly/annual reconstructions; ND: no detected alignment beyond the annual reconstructions. "
        f"$^\\dagger$: post-boundary warning under the primary rule ({n_all_post} of {n_all_det} detected cells across the eight models); no detected cell carries a shifted-date warning, and the {n_all_nd} ND cells are excluded from the warning rule by design. "
        r"The last row gives the reference residual standard deviation beyond $\mathcal{V}_W$, an indication of how much variation beyond the weekly reconstructions each series offers for detection. "
        r"$^\ddagger$Queried after the other seven models (Section~\ref{sec:setup}). "
        r"Figure~\ref{fig:closed} plots the closed-model profiles and controls; Table~\ref{tab:full_tiers} lists all coefficients and mean absolute errors.}\label{tab:rcrt}",
    ]
    # Two stacked panels (Japan and the U.S.; Germany and France), so that the table is legible in the narrow text block.
    for pnl, pair in enumerate(((0, 1), (2, 3))):
        cols = [0] + [1 + 2 * c + j for c in pair for j in (0, 1)]
        if pnl:
            out.append(r"\par\medskip")
        out += [
            r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}l" + "cl" * 2 + "}",
            r"\toprule",
            " & ".join([head1[0]] + [head1[1 + c] for c in pair]) + r" \\",
            r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
            "Model" + " & Label (MedAE) & $\\beta_{\\perp W}$ [95\\% CI]" * 2 + r" \\",
            r"\midrule",
        ]
        for i, r in enumerate(rows):
            if i == 5:
                out.append(r"\midrule")
            out.append(" & ".join(r[j] for j in cols) + r" \\")
        out += [r"\midrule", " & ".join(later_row[j] for j in cols) + r" \\"]
        out += [r"\midrule", " & ".join([sd_row[0]] + [sd_row[1 + c] for c in pair]) + r" \\", r"\bottomrule\end{tabular*}"]
    out += [r"\end{table*}"]
    write("rcrt_cells.tex", "\n".join(out))

    # Main figure: closed models x four countries. (a) continuous tier profile; (b) selected-tier slope in the
    # primary sample, the 250-observation shifted-date control and the post-boundary control.
    closed = [("claude-opus-4-5-20251101", "Opus"), ("gpt-5.4-mini-2026-03-17", "Mini"), (LATER, "5.5")]

    def cell(tag: str, k: str) -> dict:
        return (later if tag == LATER else models[tag])["series"][k]
    ticks, labels_a, labels_b = [], [], []
    pos = {}
    x = 0
    for k, cname in COUNTRIES:
        for tag, short in closed:
            x += 1
            pos[(tag, k)] = x
            ticks.append(str(x))
            sv = cell(tag, k)
            labels_a.append(short)
            labels_b.append(f"{{{short}\\\\({LABELS[sv['label']]})}}")
        x += 0.5
    # model ticks, with the country named once below each group of three
    groups = [(cname, sum(pos[(tag, k)] for tag, _ in closed) / len(closed)) for k, cname in COUNTRIES]

    def bar(xv: float, v: dict, lo_clip: float = -0.6, hi_clip: float = 1.15) -> str:
        p_, lo, hi = v["point"], v["ci"][0], v["ci"][1]
        vc = max(lo_clip, min(hi_clip, p_))
        loc = max(lo_clip, min(vc, lo))
        hic = min(hi_clip, max(vc, hi))
        return f"({xv:.2f},{vc:.3f}) += (0,{hic - vc:.3f}) -= (0,{vc - loc:.3f})"

    def axis(series_specs: list, xlabels: list, ylabel: str, title: str, country_shift: str) -> str:
        plots = []
        for style, legend, coords in series_specs:
            plots.append(r"\addplot[" + style + r",error bars/.cd,y dir=both,y explicit] coordinates {" + " ".join(coords) + "};\\addlegendentry{" + legend + "}")
        xmax = max(pos.values()) + 0.6
        return (
            r"\begin{tikzpicture}\begin{axis}[width=\textwidth,height=4.2cm,"
            r"xtick={" + ",".join(ticks) + r"},xticklabels={" + ",".join(xlabels) + r"},x tick label style={align=center,inner sep=1pt,font=\tabeight},"
            f"xmin=0.4,xmax={xmax:.1f},clip=false,"
            r"ylabel={" + ylabel + r"},ymin=-0.65,ymax=1.2,ytick={-0.5,0,0.5,1.0},tick label style={font=\tabeight},"
            r"legend style={font=\tabeight,at={(.5,1.01)},anchor=south,legend columns=-1,draw=none,/tikz/every even column/.append style={column sep=1em}},legend cell align=left]"
            "\n" + rf"\addplot[black!40,dashed,domain=0.4:{xmax:.1f},forget plot] {{0}};" + "\n"
            + rf"\addplot[black!15,dotted,domain=0.4:{xmax:.1f},forget plot] {{1}};" + "\n"
            + "\n".join(plots)
            + r"\node[anchor=north west,font=\small,fill=white,inner sep=1pt] at (rel axis cs:0.005,0.99) {" + title + "};"
            + "".join(rf"\node[anchor=north,font=\small,yshift=-{country_shift}] at (axis cs:{xc:.2f},-0.65) {{{cname}}};" for cname, xc in groups)
            + r"\end{axis}\end{tikzpicture}"
        )

    tier_specs = []
    for tier, off, style, leg in (
        ("Y", -0.22, r"blue!75!black,only marks,mark=*,mark size=2.0pt", r"$\beta_{\perp Y}$"),
        ("M", 0.0, r"teal!80!black,only marks,mark=triangle*,mark size=2.5pt", r"$\beta_{\perp M}$"),
        ("W", 0.22, r"red!75!black,only marks,mark=square*,mark size=1.9pt", r"$\beta_{\perp W}$"),
    ):
        tier_specs.append((style, leg, [bar(pos[c] + off, cell(*c)["tiers"][tier]) for c in pos]))
    ctrl_specs = []
    for key, off, style, leg in (
        ("primary", -0.22, r"black,only marks,mark=*,mark size=2.0pt", "primary sample"),
        ("shift", 0.0, r"orange!85!black,only marks,mark=diamond*,mark size=2.6pt", "dates shifted by 250 obs."),
        ("post", 0.22, r"violet!80!black,only marks,mark=square*,mark size=1.9pt", "post-boundary blocks"),
    ):
        coords = []
        for c in pos:
            sv = cell(*c)
            t_ = sv["control_fake_date"]["tier"]
            assert t_ == sv["control_post_boundary"]["tier"] == {"above_weekly": "W", "above_monthly": "M", "above_year": "Y"}[sv["label"]]
            v = {"primary": sv["tiers"][t_], "shift": sv["control_shifts"]["250"][t_], "post": sv["control_post_boundary"][t_]}[key]
            if key == "shift":
                assert abs(v["point"] - sv["control_fake_date"]["point"]) < 1e-12
            coords.append(bar(pos[c] + off, v))
        ctrl_specs.append((style, leg, coords))
    # caption facts: post-boundary block counts and the control warnings among the plotted cells
    words = {2: "two", 7: "seven", 10: "ten"}
    n_post = {tag: (later if tag == LATER else models[tag])["recent_blocks"]["post"] for tag, _ in closed}
    assert n_post == {closed[0][0]: 10, closed[1][0]: 10, LATER: 7}
    assert not any(control_warnings(cell(*c))["shifted_date"] for c in pos)
    warned = [c for c in pos if control_warnings(cell(*c))["post_target_only"]]
    # pos is ordered by country, then model; list the warnings in model order
    warned.sort(key=lambda c: [tag for tag, _ in closed].index(c[0]))
    assert warned == [("gpt-5.4-mini-2026-03-17", "FR10Y"), (LATER, "DE10Y")], "caption: the two post-boundary warnings"
    warn_txt = " and ".join(f"{NAMES[tag]} {C_MAP[k]} ($T^*={LABELS[cell(tag, k)['label']]}$)" for tag, k in warned)
    fig = (
        "% generated by make_encompassing.py; do not edit\n"
        r"\begin{figure*}[!htb]\centering"
        + axis(tier_specs, labels_a, "residual slope", "(a)", "11pt")
        + "\n\\par\\smallskip\n"
        + axis(ctrl_specs, labels_b, r"slope at $T^{\textstyle *}$", "(b)", "19pt")
        + r"\caption{Profiles of the three closed models, " + ", ".join(f"{NAMES[tag]} ({short})" for tag, short in closed[:-1]) + f", and {NAMES[closed[-1][0]]} ({closed[-1][1]}), "
        r"for the four series, with 95\% whole-block bootstrap intervals. "
        r"(a) Residual slopes beyond the annual, monthly, and weekly reconstructions; a slope of 0 marks no alignment beyond those reconstructions, and exact reproduction gives 1. "
        r"(b) For the selected tier $T^*$ of each cell (in parentheses), the slope in the primary sample, after shifting the reference dates 250 observations earlier, "
        f"and on the post-boundary blocks ({words[10]} for Opus 4.5 and GPT-5.4-mini, {words[7]} for GPT-5.5). "
        f"A positive lower bound in a control is a warning; the {words[len(warned)]} warnings are {warn_txt}, both post-boundary. "
        r"Intervals are clipped to $[-0.60, 1.15]$; exact values are in Tables~\ref{tab:full_tiers}, \ref{tab:controls}, and~\ref{tab:gpt55}.}"
        r"\label{fig:closed}\end{figure*}"
    )
    write("closed_figure.tex", fig)

    # Introduction figure: the same model (Opus 4.5) on U.S. and Japanese yields, full continuous profile.
    opus_tag = "claude-opus-4-5-20251101"
    tiers_t = [("level", r"level"), ("Y", r"{beyond\\annual}"), ("M", r"{beyond\\monthly}"), ("W", r"{beyond\\weekly}")]
    t_specs = []
    for k, cname, off, style in (
        ("US10Y", "U.S.", -0.06, r"color=red!75!black,mark=square*,mark options={solid,fill=red!75!black},mark size=1.8pt,thick"),
        ("JP10Y", "Japan", 0.06, r"color=blue!75!black,mark=*,mark options={solid,fill=blue!75!black},mark size=1.8pt,thick,dashed"),
    ):
        sv = models[opus_tag]["series"][k]
        coords = []
        for i, (t_, _) in enumerate(tiers_t, start=1):
            v = sv["tiers"][t_]
            coords.append(f"({i + off:.2f},{v['point']:.3f}) += (0,{v['ci'][1] - v['point']:.3f}) -= (0,{v['point'] - v['ci'][0]:.3f})")
        leg = f"{cname}: MedAE {sv['mae_bp_median']:.1f} bp, MeanAE {sv['mae_bp_mean']:.1f} bp"
        t_specs.append(r"\addplot[" + style + r",error bars/.cd,y dir=both,y explicit,error bar style={solid},error mark options={solid}] coordinates {" + " ".join(coords) + "};\\addlegendentry{" + leg + "}")
    us_t, jp_t = models[opus_tag]["series"]["US10Y"]["tiers"], models[opus_tag]["series"]["JP10Y"]["tiers"]
    # the caption describes this shape; fail loudly if the saved results say otherwise
    assert abs(models[opus_tag]["series"]["US10Y"]["mae_bp_median"] - models[opus_tag]["series"]["JP10Y"]["mae_bp_median"]) < 0.05
    assert us_t["W"]["ci"][0] > 0 and jp_t["W"]["ci"][0] < 0 < jp_t["W"]["ci"][1]
    teaser = (
        "% generated by make_encompassing.py; do not edit\n"
        r"\begin{figure}[!htb]\centering"
        r"\begin{tikzpicture}\begin{axis}[width=0.68\textwidth,height=4.3cm,"
        r"xtick={1,2,3,4},xticklabels={" + ",".join(lbl for _, lbl in tiers_t) + r"},tick label style={font=\tabeight},x tick label style={align=center},"
        r"xmin=0.6,xmax=4.4,ymin=-0.2,ymax=1.1,ytick={0,0.5,1.0},ylabel={slope},ylabel style={font=\small},"
        r"legend style={font=\tabeight,at={(0.5,-0.26)},anchor=north,draw=none,fill=none,legend columns=1},legend cell align=left]"
        "\n" + r"\addplot[black!40,dashed,domain=0.6:4.4,forget plot] {0};" + "\n"
        + r"\addplot[black!15,dotted,domain=0.6:4.4,forget plot] {1};" + "\n"
        + "\n".join(t_specs)
        + r"\end{axis}\end{tikzpicture}"
        + r"\caption{Opus 4.5's answers for U.S.\ and Japanese ten-year yields have the same median absolute error, "
        r"yet alignment beyond weekly reconstructions is detected only for its U.S.\ answers. "
        r"Each point is the slope of the answers on the reference, either across block means (level) or on the part of each 21-day block "
        r"left after removing the specified annual, monthly, or weekly reconstructions (Section~\ref{sec:rcrt}). "
        r"A slope of 0 indicates no alignment beyond the removed reconstructions, and exact reproduction gives 1 (a slope of 1 does not by itself imply exact reproduction); bars are 95\% whole-block bootstrap intervals "
        r"over 60 blocks per series.}\label{fig:teaser}\end{figure}"
    )
    write("teaser_figure.tex", teaser)

    # Open-weight tier profiles (Appendix figure, 2x2 PGFPlots)
    open_models = [(tag, mv) for tag, mv in models.items() if mv["kind"] == "open"]
    axes = []
    for k, cname in COUNTRIES:
        plots = []
        offsets = {"Y": -0.18, "M": 0.0, "W": 0.18}
        styles = {
            "Y": r"blue!75!black,only marks,mark=*,mark size=1.6pt",
            "M": r"teal!80!black,only marks,mark=triangle*,mark size=2.0pt",
            "W": r"red!75!black,only marks,mark=square*,mark size=1.5pt",
        }
        leg = {"Y": r"$\beta_{\perp Y}$", "M": r"$\beta_{\perp M}$", "W": r"$\beta_{\perp W}$"}
        for tier in ("Y", "M", "W"):
            coords = [bar(j + offsets[tier], mv["series"][k]["tiers"][tier]) for j, (tag, mv) in enumerate(open_models, 1)]
            plots.append(
                r"\addplot[" + styles[tier] + r",error bars/.cd,y dir=both,y explicit] coordinates {"
                + " ".join(coords) + "};\\addlegendentry{" + leg[tier] + "}"
            )
        n_open = len(open_models)
        axes.append(
            r"\begin{tikzpicture}\begin{axis}[width=.47\textwidth,height=4.4cm,title style={yshift=12pt,text height=1.6ex,text depth=.4ex},title={"
            + cname
            + r"},xtick={" + ",".join(str(j) for j in range(1, n_open + 1)) + r"},xticklabels={" + ",".join(SHORT[t] for t, _ in open_models)
            + r"},x tick label style={rotate=35,anchor=north east,font=\tabeight},"
            r"ylabel={residual slope},ymin=-0.62,ymax=1.18,ytick={-0.5,0,0.5,1.0},tick label style={font=\tabeight},"
            # Only the first panel's legend is shown below the figure; the rest get unused names.
            + r"legend to name=open-profiles-legend" + (f"-{len(axes)}" if axes else "") + ","
            + r"legend columns=3,legend style={font=\tabeight,draw=none,/tikz/every even column/.append style={column sep=1em}}]"
            "\n"
            + rf"\addplot[black!35,dashed,domain=0.5:{n_open + 0.5},forget plot] {{0}};"
            "\n"
            + rf"\addplot[black!15,dotted,domain=0.5:{n_open + 0.5},forget plot] {{1}};"
            "\n"
            + "\n".join(plots)
            + r"\end{axis}\end{tikzpicture}"
        )
    fig = (
        "% generated by make_encompassing.py; do not edit\n"
        r"\begin{figure*}[!htb]\centering"
        + "\n".join(axes[:2])
        + "\n\\par\\medskip\n"
        + "\n".join(axes[2:])
        + r"\par\smallskip\pgfplotslegendfromname{open-profiles-legend}\par"
        + r"\caption{Continuous tier profiles $(\beta_{\perp Y}, \beta_{\perp M}, \beta_{\perp W})$ of the five open-weight models with 95\% whole-block bootstrap intervals. "
        r"Dashed line at 0 marks no alignment beyond the removed reconstructions; dotted line at 1 marks the slope of exact reproduction. "
        r"Points and intervals are clipped at $[-0.60, 1.15]$; unclipped values and $\beta_{\mathrm{level}}$ appear in Table~\ref{tab:full_tiers}.}"
        r"\label{fig:open_profiles}\end{figure*}"
    )
    write("profile_figure.tex", fig)

    # Full tier profile longtable (Appendix); the daily-change correlation comes from experiments/daily_change.py (#400)
    # GPT-5.5 follows the seven models; its correlation is in its post-hoc sensitivity archive (same definition, #400)
    dc = {k_: v_["dc"] for k_, v_ in load("daily-change-20261124")["real"].items()}
    later_e = load("gpt55-sensitivity-20261206")["E_errors_and_daily_change"]["series"]
    for k, _ in COUNTRIES:
        e, sv = later_e[k], later["series"][k]
        assert e["valid_blocks"] == sv["n_valid_blocks"] and e["medae_bp"] == sv["mae_bp_median"] and e["mae_bp_mean"] == sv["mae_bp_mean"]
        dc[f"{LATER}|{k}"] = e["daily_change_corr"]
    full_rows = []
    for tag, mv in [*models.items(), (LATER, later)]:
        for k, cname in COUNTRIES:
            sv = mv["series"][k]
            td = sv["tiers"]
            full_rows.append([
                SHORT[tag],
                k[:2],
                str(sv["n_valid_blocks"]),
                LABELS[sv["label"]] + (r"$^\dagger$" if control_warnings(sv)["post_target_only"] else ""),
                f"{sv['mae_bp_median']:.1f}",
                f"{sv['mae_bp_mean']:.1f}",
                m(dc[f"{tag}|{k}"]),
                ci(td["level"]),
                ci(td["Y"]),
                ci(td["M"]),
                ci(td["W"]),
            ])
    assert len(full_rows) == 32
    check_gpt55_rows(full_rows[28:], later)
    make_longtable(
        "full_tiers.tex",
        "Complete pre-boundary continuous tier profiles $(\\beta_{\\mathrm{level}}, \\beta_{\\perp Y}, \\beta_{\\perp M}, \\beta_{\\perp W})$ with marginal 95\\% block-bootstrap intervals, "
        "labels, valid block counts, median and mean absolute errors (MedAE, MeanAE; bp), and the correlation of daily changes (Daily corr.; uncentered, pooled over adjacent-day pairs of the valid blocks). Series: Japan (JP), United States (US), Germany (DE), and France (FR). "
        "Models are abbreviated as Llama 3.3 70B (Llama), Gemma 3 27B/12B (G27B/G12B), Olmo 3.1 32B (Olmo), gpt-oss-120b (OSS), Opus 4.5 (Opus) and GPT-5.4-mini (Mini); GPT-5.5 is not abbreviated. $^\\dagger$: post-boundary warning under the primary rule.",
        "tab:full_tiers",
        ["Model", "Series", "Blocks", "Label", "MedAE", "MeanAE", tablefmt.stack("Daily", "corr.", align="r"), r"$\beta_{\mathrm{level}}$", r"$\beta_{\perp Y}$", r"$\beta_{\perp M}$", r"$\beta_{\perp W}$"],
        full_rows,
        "llrcrrr" + r"!{\hspace{\ltgap}}l" * 4,   # extra space before the correlation and interval columns
        # 7 pt in both versions: the 32 rows then fit one landscape page of the narrow text block
        size=r"\byvenue{\tabseven\setlength{\tabcolsep}{4pt}\setlength{\ltgap}{1pt}}{\tabseven\setlength{\tabcolsep}{4pt}\setlength{\ltgap}{4pt}}",
        landscape="both",
    )

    # The original all-cell controls-and-seeds table was unreadably narrow.
    # Separate detected-cell controls, post-level sensitivity inputs, and all-cell seed stability.
    ctrl_rows, post_level_rows, seed_rows = [], [], []
    for tag, mv in models.items():
        for k, cname in COUNTRIES:
            sv = mv["series"][k]
            lb = LABELS[sv["label"]]
            ss = sv["seed_stability"]
            sdist = ", ".join(f"{LABELS[l]}:{c}" for l, c in ss["label_counts"].items())
            seed_rows.append([
                SHORT[tag], k[:2], lb, sdist,
                str(ss["fake_flag_count"]), LABELS[ss["b20k_label"]],
            ])
            if lb in ("ND", "UD"):
                continue  # These controls were not tested for non-detections.
            fk, pt = sv["control_fake_date"], sv["control_post_boundary"]
            warnings = control_warnings(sv)
            flag = []
            for name, key in (("shift", "shifted_date"), ("post", "post_target_only")):
                if warnings[key] is True:
                    flag.append(name)
                elif warnings[key] is None:
                    flag.append(f"{name} untested")
            fl_s = "+".join(flag) or "none"
            if warnings["post_target_only"] and warnings["post_level_and_target"] is False:
                fl_s += r"$^\ddagger$"
            ctrl_rows.append([
                SHORT[tag], k[:2], lb, ci(fk), ci(pt[pt["tier"]]), fl_s,
            ])
            post_level_rows.append([
                SHORT[tag], k[:2], lb, ci(pt["level"]), fl_s,
            ])
    n_det_ctrl = len(ctrl_rows)
    assert n_det_ctrl == 12 and len(seed_rows) == 28

    make_longtable(
        "controls.tex",
        f"Selected-tier controls for the {n_det_ctrl} detected model--series cells; ND cells are excluded from the warning rule. "
        r"Shift-250 and post-boundary columns report the 95\% interval for the selected $\beta_{\perp T^*}$. "
        r"A positive 2.5th percentile is a warning under the primary target-only rule; "
        r"$^\ddagger$ identifies the warning removed by the level-and-target rule. "
        r"Post-boundary level slopes are in Table~\ref{tab:control_levels}.",
        "tab:controls",
        ["Model", "Mkt", "Tier", r"Shift-250 $\beta_{\perp T^*}$",
         r"Post $\beta_{\perp T^*}$", "Warning"],
        ctrl_rows, "llclll", keep_together=True,
    )
    make_longtable(
        "control_levels.tex",
        "Post-boundary level slopes for the detected cells, retained to evaluate the "
        r"level-and-target sensitivity rule. The primary rule is target-only; $^\ddagger$ identifies the warning removed by the level-and-target rule.",
        "tab:control_levels",
        ["Model", "Mkt", "Tier", r"Post $\beta_{\mathrm{level}}$", "Warning"],
        post_level_rows, "llcll", keep_together=True,
    )
    make_longtable(
        "seed_stability.tex",
        r"Computational stability for all 28 pre-boundary cells. The 100-seed column gives "
        r"the distribution of sequential labels with $B=2{,}000$ bootstrap draws; "
        r"Shift flags counts shifted-date warnings over detected draws (ND cells excluded), "
        r"and $B=20{,}000$ gives the higher-resample label.",
        "tab:seed_stability",
        ["Model", "Mkt", "Gate", "100-seed", "Shift flags", r"$B=20{,}000$"],
        seed_rows, "llclrc", keep_together=True,
    )

    # Country differences (Appendix: closed models + Llama)
    cd_rows = []
    for tag in ("claude-opus-4-5-20251101", "gpt-5.4-mini-2026-03-17", "llama33-70b-awq"):
        mv = models[tag]
        # Contrasts with the United States are shown as U.S. minus the other country, as in the main text; the saved
        # result holds Japan minus U.S., so that row is negated (point and interval ends) for display only.
        saved = mv["country_differences"]
        for k1, k2 in (("US10Y", "JP10Y"), ("US10Y", "DE10Y"), ("US10Y", "FR10Y"), ("JP10Y", "DE10Y"), ("JP10Y", "FR10Y"), ("DE10Y", "FR10Y")):
            if f"{k1}-{k2}" in saved:
                dv = saved[f"{k1}-{k2}"]
            else:
                rev = saved[f"{k2}-{k1}"]
                dv = {"n_common_blocks": rev["n_common_blocks"],
                      **{t: {"point": -rev[t]["point"], "ci": [-rev[t]["ci"][1], -rev[t]["ci"][0]]} for t in ("Y", "M", "W")}}
            cd_rows.append([
                NAMES[tag],
                f"{C_MAP[k1]} $-$ {C_MAP[k2]}",
                str(dv["n_common_blocks"]),
                ci(dv["Y"]),
                ci(dv["M"]),
                ci(dv["W"]),
            ])
        assert len(saved) == 6
    make_table(
        "country_diffs.tex",
        r"Paired block-bootstrap country contrasts (same block weights, 2,000 resamples) for Opus 4.5, GPT-5.4-mini, and Llama 3.3 70B (GPT-5.5 contrasts appear in Table~\ref{tab:gpt55}).",
        "tab:country_diffs",
        ["Model", "Contrast", "Blk", r"$\Delta\beta_{\perp Y}$", r"$\Delta\beta_{\perp M}$", r"$\Delta\beta_{\perp W}$"],
        cd_rows,
        "llclll",
        env="table*",
        size=r"\tabseven\setlength{\tabcolsep}{3pt}",
    )

    # Models metadata table (Appendix)
    m_rows = []
    for tag, full_name, kind_str, bnd in MODELS_META:
        mm = models[tag]
        if mm["kind"] == "open":
            rc = "0/0/15"
            nv = f"{6300 - mm['answers']['not_numeric_only']:,}/6,300"
        else:
            rb = mm["recent_blocks"]
            rc = f"{rb['pre']}/{rb['straddle']}/{rb['post']}"
            nv = "6,300/6,300"  # Numeric task only; auxiliary two-choice answers remain archived
        m_rows.append([full_name, kind_str, bnd, rc, nv])
    rb = later["recent_blocks"]
    m_rows.append([r"\texttt{" + LATER + r"}$^\ddagger$", "closed, Batch API, no reasoning", "Dec 2025 (vendor)", f"{rb['pre']}/{rb['straddle']}/{rb['post']}",
                   "6,300/6,300"])
    make_table(
        "models.tex",
        "Evaluated models, developer-stated knowledge boundaries, recent-block counts relative to the boundary (pre/straddle/post; only post-boundary blocks enter the post-boundary control), and format-valid responses. "
        r"$^\ddagger$Queried after the other seven models.",
        "tab:models",
        ["Model", "Type", "Stated boundary", tablefmt.stack("Recent", "(pre/str/post)"), tablefmt.stack("Valid numerical", "answers", align="r")],
        m_rows,
        r"l>{\raggedright\arraybackslash}p{2.7cm}>{\raggedright\arraybackslash}p{4.4cm}cr",
        narrow_cols=r"l>{\raggedright\arraybackslash}p{1.75cm}>{\raggedright\arraybackslash}p{2.9cm}cr", narrow_sep="2.5pt",
        env="table*",
        size=r"\tabseven",
        place="!htbp",
    )

    # Auxiliary two-choice accuracy (Appendix)
    tc_rows = []
    for tag, mv in models.items():
        for k in ("JP10Y", "US10Y"):
            tc = mv["two_choice"][k]
            tc_rows.append([
                NAMES[tag],
                C_MAP[k],
                f"{tc['n_pairs_two_choice_valid']}/{tc['n_pairs_both_valid']}",
                ci(tc["all"]["two_choice"]),
                ci(tc["all"]["numeric_sign"]),
                ci(tc["h5"]["two_choice"]),
                ci(tc["h5"]["numeric_sign"]),
            ])
    make_table(
        "twochoice.tex",
        "Auxiliary directional balanced accuracy across 15 sampled blocks: the mean of accuracy on reference increases and decreases. Pair counts (direct/both) pool both horizons: the first count excludes unchanged references and missing direct choices; the second also requires both numerical answers. "
        "Both scores use the first set of pairs. The numerical-sign score counts missing numerical answers and zero differences as incorrect. Intervals resample whole blocks. Both horizons are pooled for the all-pairs scores; $h=5$ scores use only five-step pairs.",
        "tab:twochoice",
        ["Model", "Country", "Pairs (direct/both)", "2-choice (all)", "Num.\\ sign (all)", "2-choice ($h=5$)", "Num.\\ sign ($h=5$)"],
        tc_rows,
        "llcllll",
        env="table*",
        size=r"\tabseven",
    )


def render_robustness(main_d: dict, rob_d: dict, later: dict, sens: dict) -> None:
    """later: the GPT-5.5 record of the primary archive; sens: its post-hoc offline sensitivity archive (rows after the seven models)."""
    models = main_d["models"]

    # 1. German WT1010 sensitivity
    wt = rob_d["de_wt1010_sensitivity"]
    c_sens = sens["C_de_wt1010"]
    assert c_sens["wt1010_sha256"] == wt["wt1010_sha256"] and c_sens["wt1010_sha256_equals_robustness_file"]
    later_cm = later["series"]["DE10Y"]
    assert c_sens["primary_reference"]["label"] == later_cm["label"] and c_sens["primary_reference"]["tiers"] == later_cm["tiers"]
    wt_cells = {**wt["models"], LATER: c_sens["wt1010_reference"]}
    wt_cm = {**{tag: models[tag]["series"]["DE10Y"] for tag in wt["models"]}, LATER: later_cm}
    assert wt_cells[LATER]["label"] == later_cm["label"], "caption: every model keeps its German gate under WT1010"
    wt_rows = []
    for tag, sv_wt in wt_cells.items():
        sv_cm = wt_cm[tag]
        wt_rows.append([
            NAMES[tag],
            LABELS[sv_cm["label"]],
            LABELS[sv_wt["label"]],
            ci(sv_cm["tiers"]["Y"]),
            ci(sv_wt["tiers"]["Y"]),
            ci(sv_cm["tiers"]["M"]),
            ci(sv_wt["tiers"]["M"]),
            ci(sv_wt["tiers"]["W"]),
        ])
    wt_agree = sum(sv_wt["label"] == wt_cm[tag]["label"] for tag, sv_wt in wt_cells.items())
    assert wt_agree == len(wt_cells) == 8
    wt_flags = sum(len(primary_flags(sv_wt)) for sv_wt in wt_cells.values())
    assert wt_flags == 0, f"Expected zero WT1010 flags, got {wt_flags}"
    # GPT-5.5 carries a post-boundary warning on the primary German reference (Table S15), so the count names the reference it is for
    assert primary_flags(later_cm) == ["control_failed_post_boundary"]
    make_table(
        "wt1010_sensitivity.tex",
        f"German Bund reference-convention sensitivity across all eight models: term-structure benchmark vs.\\ Bundesbank official on-the-run 10-year Bund (\\texttt{{WT1010}}, "
        f"{wt['n_common_days']:,} common dates, mean spread {m(wt['diff_bp_mean'])} bp $\\pm$ {wt['diff_bp_sd']:.2f} bp, daily-change correlation {wt['daily_diff_corr']:.3f}). "
        f"All {wt_agree} of {len(wt_cells)} models retain identical discrete gates, with {wt_flags} control flags under \\texttt{{WT1010}}. "
        "CM: the term-structure par yield used as the main reference; WT: \\texttt{WT1010}.",
        "tab:wt1010",
        ["Model", "Gate (CM)", "Gate (WT)", r"$\beta_{\perp Y}$ (CM)", r"$\beta_{\perp Y}$ (WT)", r"$\beta_{\perp M}$ (CM)", r"$\beta_{\perp M}$ (WT)", r"$\beta_{\perp W}$ (WT)"],
        wt_rows,
        "lcclllll",
        env="table*",
        size=r"\tabseven",
        place="!htb",  # may follow the appendix heading on the same page
        groups=[[0, 1, 2, 3, 4], [0, 5, 6, 7]],
    )

    # 2. Japanese prompts
    ja_rows = []
    ja_flags = 0
    for tag, kv in rob_d["japanese_prompts"].items():
        for k, cname in COUNTRIES:
            sv = kv[k]
            ja_flags += len(primary_flags(sv))
            en_sv = models[tag]["series"][k]
            ja_rows.append([
                NAMES[tag],
                cname,
                LABELS[en_sv["label"]],
                LABELS[sv["label"]] + ("*" if primary_flags(sv) else ""),
                ci(sv["tiers"]["Y"]),
                ci(sv["tiers"]["M"]),
                ci(sv["tiers"]["W"]),
                ci(sv["ja_minus_en"]["W"]),
            ])
    assert ja_flags == 0, f"Expected zero JA flags, got {ja_flags}"
    make_table(
        "ja_robustness.tex",
        f"Japanese-language prompt comparison for Llama 3.3 70B, Gemma 3 27B, and Opus 4.5 (identical blocks and dates; one generation per language). "
        f"All {len(ja_rows)} cells carry {ja_flags} control flags (ND cells excluded from the warning rule); $\\Delta\\beta_{{\\perp W}}$ gives the paired Japanese-minus-English block-bootstrap difference.",
        "tab:ja",
        ["Model", "Country", "Gate (EN)", "Gate (JA)", r"$\beta_{\perp Y}$ (JA)", r"$\beta_{\perp M}$ (JA)", r"$\beta_{\perp W}$ (JA)", r"$\Delta\beta_{\perp W}$ (JA$-$EN)"],
        ja_rows,
        "llccllll",
        env="table*",
        size=r"\tabseven",
        groups=[[0, 1, 2, 3, 4, 5], [0, 1, 6, 7]],
    )

    # 3. Opus US10Y 4-repeat stability
    rep = rob_d["opus_us10y_repeats"]
    rep_rows = []
    rep_flags = 0
    for rn, sv in rep["runs"].items():
        rep_flags += len(primary_flags(sv))
        c_str = "--" if rn == "primary" else ci(rep["contrasts"][f"{rn}_minus_primary"]["W"], ".3f")
        rep_rows.append([
            rn,
            LABELS[sv["label"]],
            f"{sv['mae_bp_median']:.1f}",
            ci(sv["tiers"]["Y"], ".3f"),
            ci(sv["tiers"]["M"], ".3f"),
            ci(sv["tiers"]["W"], ".3f"),
            m(sv["control_fake_date"]["lower"], ".3f"),
            c_str,
        ])
    assert rep_flags == 0 and all(sv["label"] == "above_weekly" for sv in rep["runs"].values())
    make_table(
        "repeat_robustness.tex",
        f"Same-prompt repeat generations for Opus 4.5 on U.S.\\ 10-year yields (primary plus three independent Batch runs). "
        f"All {len(rep_rows)} runs classify as W with {rep_flags} control flags; $\\Delta\\beta_{{\\perp W}}$ is the paired difference relative to the primary run. "
        f"Intervals use this analysis's own bootstrap draws; for the primary run they differ from those of Table~\\ref{{tab:us_label}} in the third decimal.",
        "tab:repeats",
        ["Run", "Gate", "MedAE", r"$\beta_{\perp Y}$", r"$\beta_{\perp M}$", r"$\beta_{\perp W}$", tablefmt.stack("Shift-250", "lower bound", align="r"),
         r"$\Delta\beta_{\perp W}$"],
        rep_rows,
        "lcrlllll",
        env="table*",
        size=r"\tabseven",
        narrow_groups=[[0, 1, 2, 3, 4], [0, 1, 5, 6, 7]],
    )

    # 4. Rounding ablation figure + Granularity & series variation table
    rnd = rob_d["rounding_ablation"]
    assert all(v["label"] == "above_weekly" for v in rnd.values()), "Expected W across all rounding grids"
    panels = []
    for k, cname in COUNTRIES:
        plots = []
        for tier, style, leg in [("M", "teal!80!black,mark=triangle*", r"$\beta_{\perp M}$"), ("W", "red!75!black,mark=square*", r"$\beta_{\perp W}$")]:
            co = " ".join(
                f"({i},{rnd[f'{k}|step{step:g}']['tiers'][tier]['point']:.4f})"
                for i, step in enumerate((0.0, 0.1, 1.0, 5.0, 10.0))
            )
            plots.append(r"\addplot[" + style + "] coordinates {" + co + r"};\addlegendentry{" + leg + "}")
        panels.append(
            r"\begin{tikzpicture}\begin{axis}[width=.46\textwidth,height=4.0cm,title style={yshift=10pt,text height=1.6ex,text depth=.4ex},title={"
            + cname
            + r"},xtick={0,1,2,3,4},xticklabels={0,0.1,1,5,10},xlabel={rounding step (bp)},ylabel={residual slope},ymin=0.7,ymax=1.25,"
            r"tick label style={font=\tabeight},legend style={font=\tabeight,at={(.5,1.02)},anchor=south,legend columns=2,/tikz/every even column/.append style={column sep=.8em}}]"
            + "".join(plots)
            + r"\end{axis}\end{tikzpicture}"
        )
    write(
        "rounding_figure.tex",
        "% generated by make_encompassing.py; do not edit\n"
        r"\begin{figure*}[t]\centering"
        + "\n".join(panels[:2])
        + "\n\\par\\medskip\n"
        + "\n".join(panels[2:])
        + r"\caption{Deterministic noise-free rounding of exact daily reference yields across all four countries retains above-weekly (W) classification at every tested grid from 0.1 bp to 10 bp.}"
        r"\label{fig:rounding}\end{figure*}",
    )

    fac_d = json.loads((RESULTS / "rcrt-factors-20261111.json").read_text(encoding="utf-8"))
    fac_rows, fac_counts = [], {}
    for k, cname in COUNTRIES:
        counts = [x for x in fac_d["public_counts"] if x["country"] == k]
        assert len(counts) == 3 and all(x["count"] is not None for x in counts)
        fac_counts[k] = [x["count"] for x in counts]
        fac_rows.append([cname, *[f"{c:,}" for c in fac_counts[k]]])
    # Discussion prose: the U.S. phrases are the most frequent; the Japanese phrases are more frequent than the German ones,
    # yet no closed model has a larger above-weekly slope for Japan than for Germany.
    assert all(fac_counts["US10Y"][i] > max(fac_counts[k][i] for k in ("JP10Y", "DE10Y", "FR10Y")) for i in range(3))
    assert all(fac_counts["JP10Y"][i] > fac_counts["DE10Y"][i] for i in range(3))
    closed_cells = [models["claude-opus-4-5-20251101"], models["gpt-5.4-mini-2026-03-17"], later]
    assert all(mv["series"]["JP10Y"]["tiers"]["W"]["point"] < mv["series"]["DE10Y"]["tiers"]["W"]["point"] for mv in closed_cells)
    make_table(
        "factors.tex",
        f"Counts of three phrases naming each ten-year yield in the public Olmo infini-gram index {fac_d['index']}: "
        "``10-year [name] yield'', ``10-year [name] yields'', and ``10-year [name] yield was'', with [name] set to JGB, Treasury, Bund, and OAT, respectively. "
        "The counts cover general mentions in an open corpus, not date-specific values or the training data of the closed models.",
        "tab:factors",
        ["Country", "yield", "yields", "yield was"],
        fac_rows,
        "lrrr",
        env="table*",
        place="!htb",
        size=r"\tabeight",
    )

    # Subperiod and trimming are separate analyses; keep all 32 cells (seven models, then GPT-5.5) and all reported slopes.
    sp = {**rob_d["subperiod_and_trimmed_profiles"], LATER: sens["B_subperiod_and_trimmed"]["series"]}
    assert list(sp) == [*models, LATER]
    period_rows, trim_rows = [], []
    for tag in sp:
        for k, cname in COUNTRIES:
            cell = sp[tag][k]
            pre, post, tr = cell["2011-2016"], cell["2017-2022"], cell["trim_top10pct_var"]
            name = SHORT[tag]   # the abbreviations of Table 11
            period_rows.append([
                name, k[:2], LABELS[pre["gate_if_ge30"]],
                ci(pre["tiers"]["W"]), ci(post["tiers"]["W"]),
            ])
            trim_rows.append([
                name, k[:2], LABELS[tr["gate_if_ge30"]],
                ci(tr["tiers"]["Y"]), ci(tr["tiers"]["M"]), ci(tr["tiers"]["W"]),
            ])
    assert len(period_rows) == len(trim_rows) == 32
    # the captions give these block counts for every cell
    assert all((c["2011-2016"]["n_blocks"], c["2017-2022"]["n_blocks"], c["trim_top10pct_var"]["n_blocks"]) == (31, 29, 54)
               for kv in sp.values() for c in kv.values())
    make_longtable(
        "subperiod_profiles.tex",
        "Subperiod profiles: 2011--2016 (31 blocks, eligible for sequential "
        "classification when at least 30 are valid) and 2017--2022 (29 blocks, "
        "below the 30-block gate floor; intervals are descriptive). "
        r"Values are above-weekly slopes $\beta_{\perp W}$ with 95\% block-bootstrap intervals. "
        r"UD: fewer than 30 valid blocks, or $>10\%$ unsolvable bootstrap draws (Section~\ref{sec:labels}).",
        "tab:subperiod_profiles",
        ["Model", "Mkt", "11--16 Gate", r"11--16 $\beta_{\perp W}$",
         r"17--22 $\beta_{\perp W}$"],
        period_rows, "llcll", keep_together=True,
    )
    make_longtable(
        "trimmed_profiles.tex",
        "Profiles after excluding the six highest within-block variance blocks "
        r"per country (top 10\%, 54 blocks retained). All 32 model--country cells "
        r"are reported with 95\% whole-block bootstrap intervals.",
        "tab:trimmed_profiles",
        ["Model", "Mkt", "Gate", r"Trim $\beta_{\perp Y}$",
         r"Trim $\beta_{\perp M}$", r"Trim $\beta_{\perp W}$"],
        trim_rows, "llclll", keep_together=True,
    )


def render_robust_summary(main_d: dict, rob_d: dict, chk_d: dict, mini_chk: dict, later: dict, sens: dict) -> None:
    """Main-text summary: the U.S. above-weekly slope of the closed models under each check (details in the supplement).
    GPT-5.5 enters the offline rows only (sens: its post-hoc sensitivity archive); the rows that need new queries are not run for it."""
    opus, mini = "claude-opus-4-5-20251101", "gpt-5.4-mini-2026-03-17"
    sp = {**rob_d["subperiod_and_trimmed_profiles"], LATER: sens["B_subperiod_and_trimmed"]["series"]}
    reps = [rv["tiers"]["W"]["point"] for name, rv in rob_d["opus_us10y_repeats"]["runs"].items() if name != "primary"]
    assert len(reps) == 3

    def sub(key: str) -> list[str]:
        cells = [sp[tag]["US10Y"][key] for tag in (opus, mini, LATER)]
        assert len({c["n_valid_blocks"] for c in cells}) == 1
        return [str(cells[0]["n_valid_blocks"]), *[ci(c["tiers"]["W"]) for c in cells]]

    primary = [main_d["models"][tag]["series"]["US10Y"] for tag in (opus, mini)] + [later["series"]["US10Y"]]
    assert all(c["n_valid_blocks"] == 60 for c in primary)
    rows = [
        ["Primary sample", "60", *[ci(c["tiers"]["W"]) for c in primary]],
        ["Blocks in 2011--2016", *sub("2011-2016")],
        ["Blocks in 2017--2022", *sub("2017-2022")],
        ["Six highest-variance blocks excluded", *sub("trim_top10pct_var")],
        [r"Replication dates", r"\hoBlocks", r"\hoOpusUSW~\hoOpusUSWCI", r"\hoMiniUSW~\hoMiniUSWCI", "--"],
        ["Common-name series label", "60", ci(chk_d["check_cell"]["tiers"]["W"]), ci(mini_chk["check_cell"]["tiers"]["W"]), "--"],
        ["Japanese-language prompt", "60", ci(rob_d["japanese_prompts"][opus]["US10Y"]["tiers"]["W"]), "--", "--"],
        ["Three repeated generations (range)", "60", f"{min(reps):.2f}--{max(reps):.2f}", "--", "--"],
    ]
    make_table(
        "robust_summary.tex",
        r"U.S.\ above-weekly slope $\beta_{\perp W}$ of the closed models under alternative samples and prompts, with 95\% whole-block bootstrap intervals. "
        r"Every row with an interval has a positive lower bound. Blocks: number of 21-day blocks; the 2017--2022 half has one block fewer than the 30 required for a label, so its row is descriptive. --: not run. "
        r"The repeated generations give the range of the three point estimates.",
        "tab:robust_summary",
        ["Sample or prompt", "Blocks", "Opus 4.5", "GPT-5.4-mini", "GPT-5.5"],
        rows,
        "lclll",
        env="table*",
        place="!htb",  # follows the opening paragraph of its section
    )
    for row in rows[:4] + rows[5:7]:
        for cell in row[2:]:
            if cell != "--" and not float(cell.split("[")[1].split(",")[0].replace(r"\ensuremath{-}", "-")) > 0:
                raise ValueError("robust_summary caption states a positive lower bound in every row")


def render_us_label_check(main_d: dict, chk_d: dict, model="claude-opus-4-5-20251101",
                          filename="us_label_check.tex", label="tab:us_label") -> None:
    cc = chk_d["check_cell"]
    pri = main_d["models"][model]["series"]["US10Y"]
    paired = chk_d["paired_check_minus_primary"]
    a75 = chk_d["answers_all_75_blocks"]
    a60 = chk_d["answers_pre_60_blocks"]
    c_diffs = chk_d["check_country_differences"]
    p_diffs = main_d["models"][model]["country_differences"]
    ss_chk = cc["seed_stability"]
    n_seeds_chk = ss_chk["n_seeds"]
    n_chk_lb = ss_chk["label_counts"].get(cc["label"], 0)
    b20k_chk = LABELS[ss_chk["b20k_label"]]

    rows = [
        [
            "Primary (constant maturity)",
            LABELS[pri["label"]] + ("" if not primary_flags(pri) else "*"),
            "0" if not primary_flags(pri) else ",".join(primary_flags(pri)),
            f"{pri['mae_bp_median']:.1f}",
            ci(pri["tiers"]["level"], ".3f"),
            ci(pri["tiers"]["Y"], ".3f"),
            ci(pri["tiers"]["M"], ".3f"),
            ci(pri["tiers"]["W"], ".3f"),
        ],
        [
            "Non-CM phrasing check",
            LABELS[cc["label"]] + ("" if not primary_flags(cc) else "*"),
            "0" if not primary_flags(cc) else ",".join(primary_flags(cc)),
            f"{cc['mae_bp_median']:.1f}",
            ci(cc["tiers"]["level"], ".3f"),
            ci(cc["tiers"]["Y"], ".3f"),
            ci(cc["tiers"]["M"], ".3f"),
            ci(cc["tiers"]["W"], ".3f"),
        ],
        [
            r"Paired diff.\ (Check $-$ Primary)",
            "--",
            "--",
            f"med.\\ {a60['abs_diff_bp']['median']:.1f} bp",
            ci(paired["level"], ".3f"),
            ci(paired["Y"], ".3f"),
            ci(paired["M"], ".3f"),
            ci(paired["W"], ".3f"),
        ],
    ]
    def get_us_pair(diffs: dict, other: str) -> dict:
        kf, kr = f"US10Y-{other}", f"{other}-US10Y"
        if kf in diffs:
            return diffs[kf]
        rev = diffs[kr]
        out = {"n_common_blocks": rev["n_common_blocks"]}
        for tk in ("level", "Y", "M", "W"):
            v = rev[tk]
            out[tk] = {"point": -v["point"], "ci": [-v["ci"][1], -v["ci"][0]]}
        return out

    for other, cname in [("JP10Y", "Japan"), ("DE10Y", "Germany"), ("FR10Y", "France")]:
        pd = get_us_pair(p_diffs, other)
        cd = get_us_pair(c_diffs, other)
        rows.append([
            f"Primary: U.S. $-$ {cname}",
            "--", "--", str(pd["n_common_blocks"]),
            ci(pd["level"], ".3f"),
            ci(pd["Y"], ".3f"),
            ci(pd["M"], ".3f"),
            ci(pd["W"], ".3f"),
        ])
        rows.append([
            f"Non-CM Check: U.S. $-$ {cname}",
            "--", "--", str(cd["n_common_blocks"]),
            ci(cd["level"], ".3f"),
            ci(cd["Y"], ".3f"),
            ci(cd["M"], ".3f"),
            ci(cd["W"], ".3f"),
        ])
    make_table(
        filename,
        f"{NAMES[model]} U.S.\\ series-label sensitivity check substituting ``US 10-year government bond (Treasury) yield'' for ``US 10-year Treasury constant maturity yield'' "
        f"(all {a75['n_check_valid']:,}/{a75['n_requests']:,} valid; {a60['n_identical']:,}/{a60['n_requests']:,} identical pre-boundary values, median $|\\Delta| = {a60['abs_diff_bp']['median']:.1f}$ bp, p90 = {a60['abs_diff_bp']['p90']:.1f} bp). "
        f"Primary row and U.S.\\ contrasts report main-table estimates (Table~\\ref{{tab:full_tiers}} and Table~\\ref{{tab:country_diffs}}; level contrasts are in the code repository); paired difference uses matched bootstrap draws. "
        + ("Column MedAE / Blk: MedAE (bp) for the two runs, the median absolute difference between their answers for the paired row, and the number of blocks for the contrasts. "
           if label == "tab:us_label" else "Column MedAE / Blk as in Table~\\ref{tab:us_label}. ") +
        f"The check run achieves {n_chk_lb}/{n_seeds_chk} seed stability at \\textbf{{{LABELS[cc['label']]}}}, \\textbf{{{b20k_chk}}} at $B=20{{,}}000$, and carries {len(primary_flags(cc))} control flags; paired contrasts combine wording change with run-to-run variation.",
        label,
        ["Condition / Contrast", "Gate", "Flags", "MedAE / Blk", r"$\beta_{\mathrm{level}}$", r"$\beta_{\perp Y}$", r"$\beta_{\perp M}$", r"$\beta_{\perp W}$"],
        rows,
        "lccrllll",
        env="table*",
        size=r"\tabseven",
        place="ht!",
        groups=[[0, 1, 2, 3, 4, 5], [0, 6, 7]], narrow_groups=[[0, 1, 2, 3, 4], [0, 5, 6, 7]], narrow_sep="1.8pt",
    )


def render_blocks_figure(main_d: dict) -> None:
    """Appendix figure: one primary block each for the U.S. and Japan (selection rule fixed before plotting)."""
    f = load("rcrt-figure-blocks-20261111")
    assert f["model"] == "claude-opus-4-5-20251101"
    panels = []
    for k, title in (("US10Y", "U.S."), ("JP10Y", "Japan")):
        b = f["blocks"][k]
        assert 0 <= b["block_index"] < 60 and len(b["reference"]) == len(b["answer"]) == 21
        lines = []
        for field, style in (("reference", "black,mark=*,mark size=1.2pt,thick"), ("answer", "red!75!black,mark=o,mark size=1.4pt,mark options={solid},dashed,thick"),
                             ("week_iso", "blue!75!black,densely dotted,thick"), ("month_end", "gray,dashdotted")):
            co = " ".join(f"({i},{v:.4f})" for i, v in enumerate(b[field]) if v is not None)
            lines.append(f"\\addplot[{style}] coordinates {{{co}}};")
        legend_options = (
            r",legend to name=blocks-figure-legend,legend columns=2,"
            r"legend style={font=\tabeight,draw=none,column sep=1em},legend cell align=left"
            if k == "US10Y" else ""
        )
        legend = r"\legend{Reference,Opus 4.5 answers,ISO-week interpolation,Month-end interpolation}" if k == "US10Y" else ""
        panels.append(
            r"\begin{tikzpicture}\begin{axis}[width=.49\textwidth,height=4.4cm,title={" + f"{title}, {b['first_date']} to {b['last_date']}" + r"},"
            r"title style={font=\tabeight,text height=1.6ex,text depth=.4ex},xlabel={observation in block},ylabel={yield (\%)},tick label style={font=\tabeight},label style={font=\tabeight},"
            r"yticklabel style={/pgf/number format/fixed,/pgf/number format/precision=2}" + legend_options + "]"
            + "\n".join(lines) + legend + r"\end{axis}\end{tikzpicture}")
    write("blocks_figure.tex",
          "% generated by make_encompassing.py; do not edit\n"
          r"\begin{figure*}[!htb]\centering" + r"\hfill".join(panels)
          + r"\par\smallskip\pgfplotslegendfromname{blocks-figure-legend}\par"
          + r"\caption{One primary block for each of the U.S.\ and Japan: reference yields, Opus 4.5 answers, and ISO-week and month-end interpolations of the same reference. "
          r"Each block is the pre-boundary block with the largest short-term reference variation (standard deviation of the high-pass component of a moving-average decomposition), "
          r"a rule fixed before plotting; the U.S.\ block is therefore the most volatile in the sample. The plotted interpolations connect week-end and month-end values across the full series rather than clamping block endpoints; Section~\ref{sec:subspaces} specifies the block-local estimation spaces. These two blocks illustrate local response patterns; full-profile estimates pool all 60 blocks. "
          r"Reference sources: FRED (U.S., DGS10) \citep{fred} and the Ministry of Finance, Japan \citep{mof}.}\label{fig:blocks}\end{figure*}")


def calibration_with_dc() -> dict:
    """The 2026-11-14 calibration plus the daily-change correlation and high-pass slope from the same-seed rerun; every other value must match."""
    old, new = load("encompassing-calibration-20261114"), load("encompassing-calibration-dc-20261124")
    skip = {"code_sha256", "elapsed_s"}
    if {k: v for k, v in old.items() if k not in skip | {"scenarios"}} != {k: v for k, v in new.items() if k not in skip | {"scenarios"}}:
        raise ValueError("DC rerun differs from the saved calibration outside the scenarios")
    if old["scenarios"].keys() != new["scenarios"].keys():
        raise ValueError("DC rerun has different scenarios")
    for key, sc in old["scenarios"].items():
        ns = new["scenarios"][key]
        if {k: v for k, v in ns.items() if k not in {"dc_max", "hp_max", "cells"}} != {k: v for k, v in sc.items() if k != "cells"}:
            raise ValueError(f"DC rerun differs from the saved calibration: {key}")
        for cell, cv in sc["cells"].items():
            if {k: v for k, v in ns["cells"][cell].items() if k not in {"DC", "HP"}} != cv:
                raise ValueError(f"DC rerun differs from the saved calibration: {key} {cell}")
    return new


def main() -> None:
    main_d = load("encompassing-main-20261114")
    cal_d = calibration_with_dc()
    rob_d = load("encompassing-robustness-20261114")
    chk_d = load("us-label-check-20261114")
    mini_chk = load("us-label-check-mini-20261115")
    render_macros(main_d, cal_d, rob_d, chk_d)
    render_calibration(cal_d)
    render_main_results(main_d, load("encompassing-gpt55-20261123")["models"][LATER])
    render_blocks_figure(main_d)
    later = load("encompassing-gpt55-20261123")["models"][LATER]
    sens = load("gpt55-sensitivity-20261206")
    assert sens["model"] == LATER and sens["post_hoc"]
    render_robustness(main_d, rob_d, later, sens)
    render_robust_summary(main_d, rob_d, chk_d, mini_chk, later, sens)
    render_us_label_check(main_d, chk_d)
    render_us_label_check(main_d, mini_chk, "gpt-5.4-mini-2026-03-17",
                         "us_label_check_mini.tex", "tab:us_label_mini")
    cell = mini_chk["check_cell"]
    assert cell["label"] == mini_chk["primary_cell_encompassing"]["label"] == "above_weekly"
    opus_cell = chk_d["check_cell"]
    assert opus_cell["label"] == "above_weekly" and not primary_flags(opus_cell) and not primary_flags(cell)
    write("us_label_bullet.tex",
          r"\item \textbf{Series label:} Replacing ``US 10-year Treasury constant maturity yield'' with ``US 10-year government bond (Treasury) yield'' "
          r"leaves \textbf{W} without control warnings for both closed models "
          f"(Opus 4.5: $\\beta_{{\\perp W}} =$ {ci(opus_cell['tiers']['W'])}; GPT-5.4-mini: {ci(cell['tiers']['W'])}; "
          r"Tables~\ref{tab:us_label} and~\ref{tab:us_label_mini}). "
          "Each check is one new generation, so wording and generation variation are not separated.")
    print("Generated encompassing tables, figures, and macros into", OUT)


if __name__ == "__main__":
    main()
