"""Render the Encompassing RCRT procedure diagram (tables/procedure_figure.tex)."""
from pathlib import Path

HERE = Path(__file__).resolve().parent

STEPS = [
    (
        "Answers",
        r"One date-only numerical answer per date; answers on each non-overlapping block $b$ of 21 consecutive observations form $a_b$.",
    ),
    (
        "Nested reconstructions",
        r"On each block's 21 reference days, build $\mathcal{V}_Y \subset \mathcal{V}_M \subset \mathcal{V}_W$ spanning annual, monthly, and weekly (calendar and phase) reconstructions.",
    ),
    (
        r"Residual slopes \& labels",
        r"Mask to answered days, project onto $\mathcal{V}_T^\perp$ via $M_T = I - Q_T Q_T^\top$, bootstrap the profile $\beta_{\mathrm{level}}$, $\beta_{\perp Y}$, $\beta_{\perp M}$, $\beta_{\perp W}$, and assign a label (ND, Y, M, or W).",
    ),
    (
        "Controls",
        r"For detected cells (ND cells excluded), refit the selected tier on 250-step shifted dates and post-boundary blocks; a positive 2.5th percentile is a warning.",
    ),
]


def main():
    # Four boxes of equal width and height filling the line width in every version: TeX measures the tallest title and the
    # tallest body at the figure's type size, and every box gets those heights (titles top-aligned, bodies start level).
    gap = "0.4cm"
    setup = [
        r"\setlength{\procw}{\dimexpr(\linewidth-3\dimexpr" + gap + r"\relax)/4-10pt\relax}\setlength{\proctitle}{0pt}\setlength{\procbody}{0pt}%",
    ]
    for i, (title, body) in enumerate(STEPS):
        setup.append(rf"\procmeasure{{\textbf{{{i + 1}. {title}}}}}{{{body}}}")
    nodes, arrows = [], []
    for i, (title, body) in enumerate(STEPS):
        nodes.append(
            f"\\node[draw,rounded corners=2pt,align=left,text width=\\procw,font=\\tabseven,inner sep=5pt,anchor=north west] "
            f"(s{i}) at ({{{i}*(\\procw+10pt+{gap})}},0) "
            f"{{\\procbox{{\\textbf{{{i + 1}. {title}}}}}{{{body}}}}};"
        )
        if i:
            arrows.append(f"\\draw[->,thick] (s{i - 1}.east) -- (s{i}.west);")
    body = "\n".join(setup + [r"\begin{tikzpicture}"] + nodes + arrows + [r"\end{tikzpicture}"])
    fig = (
        "\\begin{figure*}[!htb]\\centering\n"
        + body
        + "\n"
        "\\caption{The RCRT procedure for one model--series cell. Steps 2--4 use only reference values and the fixed answers; "
        "each reconstruction space $\\mathcal{V}_{T,b}$ is constructed within its block using all 21 observation dates before restricting it to answered positions, ensuring exact invariance "
        "to any linear or convex combination of the block-local basis vectors in $\\mathcal{V}_{T,b}$. Section~\\ref{sec:calibration} evaluates Steps 2--3 on synthetic answers.}"
        "\\label{fig:procedure}\\end{figure*}"
    )
    (HERE / "tables").mkdir(exist_ok=True)
    (HERE / "tables/procedure_figure.tex").write_text(fig + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
