"""Generate displays of the pre-specified replication on dates outside the primary sample (#297) from its result archive only."""
from pathlib import Path
import hashlib
import json
import sys

HERE = Path(__file__).resolve().parent
OUT = HERE / "tables"
sys.path.insert(0, str(HERE))  # Build runs Python in isolated mode.
import tablefmt  # noqa: E402
RES = HERE.parents[1] / "results"
RESULT = RES / "heldout-dates-20261116.json"
PRIMARY = RES / "encompassing-main-20261114.json"
MANIFEST = HERE.parents[1] / "experiments" / "heldout-manifest-20261116.json"
COUNTRIES = ("US10Y", "JP10Y", "DE10Y", "FR10Y")
NAMES = {"US10Y": "U.S.", "JP10Y": "Japan", "DE10Y": "Germany", "FR10Y": "France"}
OPUS, MINI = "claude-opus-4-5-20251101", "gpt-5.4-mini-2026-03-17"
LABEL = {"above_weekly": "W", "above_monthly": "M", "above_annual": "Y", "above_year": "Y", "not_detected": "ND", "none": "ND"}
TIERS = ("level", "Y", "M", "W")
MAIN_B = "B20000"


def f2(x):
    return tablefmt.unsigned_zero(f"{x:.2f}").replace("-", "$-$")


def ci(v):
    end = lambda x: tablefmt.unsigned_zero(f"{x:.{tablefmt.bound_digits(x)}f}").replace("-", "$-$")
    return f"[{end(v[0])}, {end(v[1])}]"


def main():
    OUT.mkdir(exist_ok=True)
    r = json.loads(RESULT.read_text())
    primary = json.loads(PRIMARY.read_text())["models"]
    man = json.loads(MANIFEST.read_text())
    assert r["manifest_sha256"] == hashlib.sha256(MANIFEST.read_bytes()).hexdigest() and man["overlap_with_primary_dates"] == 0
    # the prose is written for this state of the archive; fail loudly if it changes
    expected = {OPUS: {"US10Y": "W", "JP10Y": "M", "DE10Y": "M", "FR10Y": "M"}, MINI: {"US10Y": "W", "JP10Y": "M", "DE10Y": "M", "FR10Y": "ND"}}
    lab = {}
    for model in (OPUS, MINI):
        o = r["models"][model]; cells = o["cells"]
        assert o["scored"] and o["acquisition"]["complete"] and o["final_status_counts"] == {"valid": 3360} and man["n_blocks"] == o["n_blocks"]
        assert o["hypotheses"]["H1"]["verdict"] == "再現した" and o["hypotheses"]["H2"]["verdict"] == "再現した"
        assert o["simultaneous"]["model_family_5"]["H1_all_lower_positive"] and o["simultaneous"]["model_family_5"]["H2_lower_positive"]
        assert all(cells[k]["n_valid_blocks"] == o["n_blocks"] and cells[k]["n_missing_answers"] == 0 for k in COUNTRIES)
        assert not any(cells[k]["control_shift250_flag"] for k in COUNTRIES)
        lab[model] = {k: LABEL[cells[k][MAIN_B]["label"]] for k in COUNTRIES}
        assert lab[model] == expected[model], f"prose states these replication labels for {model}"
    assert {k: LABEL[primary[OPUS]["series"][k]["label"]] for k in ("US10Y", "JP10Y")} == {"US10Y": "W", "JP10Y": "M"}
    assert {k: LABEL[primary[MINI]["series"][k]["label"]] for k in COUNTRIES} == {"US10Y": "W", "JP10Y": "Y", "DE10Y": "M", "FR10Y": "Y"}, "prose: primary labels of GPT-5.4-mini"

    o = r["models"][OPUS]; cells = o["cells"]
    ov = man["overlap_with_earlier_questions"]
    m = {"hoBlocks": str(o["n_blocks"]), "hoRequests": f"{man['n_per_model']:,}".replace(",", "{,}"),
         "hoFirstYear": min(man["first_dates"])[:4], "hoLastYear": max(man["last_dates"])[:4],
         "hoDates": str(ov["dates_in_blocks"]), "hoAskedBefore": str(ov["asked_before"]),
         "hoAfterPrimaryYears": str(sum(d[:4] > "2022" for d in man["first_dates"]))}
    for model, who in ((OPUS, "Opus"), (MINI, "Mini")):
        q = r["models"][model]
        for k, tag in (("US10Y", "US"), ("JP10Y", "JP")):
            w = q["cells"][k][MAIN_B]["tiers"]["W"]
            m[f"ho{who}{tag}W"], m[f"ho{who}{tag}WCI"] = f2(w["point"]), ci(w["ci"])
        d = q["differences"]["US10Y-JP10Y"][MAIN_B]["W"]
        m[f"ho{who}DiffUSJP"], m[f"ho{who}DiffUSJPCI"] = f2(d["point"]), ci(d["ci"])
        sim = q["simultaneous"]["model_family_5"]
        m[f"ho{who}SimDiffLo"] = f2(sim["lower"][sim["names"].index("US10Y-JP10Y|W")])
        m[f"ho{who}USLoMinAll"] = f2(min(q["cells"]["US10Y"][MAIN_B]["tiers"][t]["ci"][0] for t in TIERS))
    us = cells["US10Y"][MAIN_B]["tiers"]
    m["hoOpusUSLoMin"] = f2(min(us[t]["ci"][0] for t in TIERS))
    m["hoSimDiffLo"] = m["hoOpusSimDiffLo"]
    pooled = o["description"]["with_primary_60"]
    m["hoPooledUSW"] = f2(pooled["US10Y"]["tiers"]["W"]["point"])
    m["hoPooledJPW"] = f2(pooled["JP10Y"]["tiers"]["W"]["point"])

    rows = []
    for model, who in ((OPUS, "Opus 4.5"), (MINI, "GPT-5.4-mini")):
        q = r["models"][model]
        for n, k in enumerate(COUNTRIES):
            p = primary[model]["series"][k]
            for name, t, label, medae in (("Primary (60 blocks)", p["tiers"], LABEL[p["label"]], p["mae_bp_median"]),
                                          (f"Replication ({q['n_blocks']} blocks)", q["cells"][k][MAIN_B]["tiers"], lab[model][k], q["cells"][k]["medae_bp"])):
                first = name.startswith("Primary")
                rows.append([who if first and n == 0 else "", NAMES[k] if first else "", name, f"\\textbf{{{label}}}", f"{medae:.1f}"]
                            + [f"{f2(t[x]['point'])} {ci(t[x]['ci'])}" for x in TIERS])
        rows.append(None)
    text = [r"\begin{widefloat}\centering\tabseven",  # landscape in the narrow text block
            r"\caption{Pre-specified replication of Opus 4.5 and GPT-5.4-mini on dates disjoint from the primary sample (Section~\ref{sec:replication}). "
            r"Slopes are shown with 95\% block-bootstrap intervals ($B = 20{,}000$ for the replication). Primary estimates are from Table~\ref{tab:full_tiers}. "
            r"The pre-specified hypotheses concern the U.S.\ slopes and the U.S.-minus-Japan above-weekly contrast. The other labels are descriptive.}\label{tab:heldout}",
            ]
    # two stacked panels (level and annual tiers; monthly and weekly tiers) to stay legible at the type size
    header = ["Model", "Series", "Sample", "Label", "MedAE (bp)", r"$\beta_{\mathrm{level}}$", r"$\beta_{\perp Y}$", r"$\beta_{\perp M}$", r"$\beta_{\perp W}$"]
    body = [r"\midrule" if row is None else row for row in rows[:-1]]
    text += tablefmt.block(header, body, "lllllllll", [[0, 1, 2, 3, 4, 5, 6], [0, 1, 2, 7, 8]])
    text += [r"\end{widefloat}"]
    (OUT / "heldout.tex").write_text("\n".join(text) + "\n")
    (OUT / "heldout_macros.tex").write_text("\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in m.items()) + "\n")


if __name__ == "__main__":
    main()
