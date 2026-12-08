"""Layout helpers shared by the table generators (presentation only; cell contents are passed through unchanged).

Type sizes use the explicit macros of preamble.tex (\\tabseven, \\tabeight, ...), so that a table has the same size in every
venue version. A table too wide for the narrow text block is set as stacked panels: each panel repeats the key columns.
"""
from __future__ import annotations


def stack(*lines: str, align: str = "c") -> str:
    """A header cell broken over several lines (bottom aligned)."""
    return r"\begin{tabular}[b]{@{}" + align + "@{}}" + r"\\".join(lines) + r"\end{tabular}"


def split_cols(cols: str) -> list[str]:
    """Split a column specification ('llr', 'lp{2cm}c', '>{\\raggedright}p{2cm}') into one entry per column."""
    def group(i: int) -> int:   # index just past the brace group starting at cols[i] == "{"
        depth = 0
        for j in range(i, len(cols)):
            depth += {"{": 1, "}": -1}.get(cols[j], 0)
            if depth == 0:
                return j + 1
        raise ValueError(cols)

    out, i, prefix = [], 0, ""
    while i < len(cols):
        if cols[i] == ">":
            j = group(i + 1); prefix += cols[i:j]; i = j
        elif cols[i] in "pmb" and i + 1 < len(cols) and cols[i + 1] == "{":
            j = group(i + 1); out.append(prefix + cols[i:j]); prefix = ""; i = j
        else:
            out.append(prefix + cols[i]); prefix = ""; i += 1
    return out


def bound_digits(x: float, digits: int = 2) -> int:
    """Decimals for an interval end: one more when rounding would hide its sign (labels read bounds against 0)."""
    extra = 0
    while x and extra < 3 and round(abs(x), digits + extra) == 0:
        extra += 1
    return digits + extra


def unsigned_zero(s: str) -> str:
    """A formatted number that rounds to zero carries no sign ("-0.00" -> "0.00"); other values are unchanged."""
    t = s.lstrip("-+")
    return t if t != s and t.replace("0", "").replace(".", "") == "" else s


def panels(header: list[str], rows: list[list[str] | str], cols: str, groups: list[list[int]] | None = None,
           merge: bool = False) -> list[str]:
    """Tabular(s) with booktabs rules. groups: column indices per panel (None: one panel). A row given as a plain string
    (e.g. a \\midrule) is copied into every panel. Stacked panels are all set to the full line width, so that they have the
    same width, type size and rules (no scaling); a single panel keeps its natural width (scaled down only if it would not fit).
    merge: the panels are row blocks of one tabular, each with its own header, so that their columns line up (for panels
    whose columns are similar in width; the alignment of a position follows the first panel)."""
    spec = split_cols(cols)
    groups = groups or [list(range(len(spec)))]
    if merge and len(groups) > 1:
        width = max(len(g) for g in groups)
        pad = lambda cells: cells + [""] * (width - len(cells))
        out = [r"\begin{adjustbox}{max width=\linewidth}\begin{tabular}{" + "".join(spec[j] for j in groups[0]) + "l" * (width - len(groups[0])) + "}",
               r"\toprule"]
        for n, idx in enumerate(groups):
            if n:
                out += [r"\bottomrule\addlinespace[8pt]\toprule"]
            out += [" & ".join(pad([header[j] for j in idx])) + r" \\", r"\midrule"]
            out += [r if isinstance(r, str) else " & ".join(pad([r[j] for j in idx])) + r" \\" for r in rows]
        out.append(r"\bottomrule\end{tabular}\end{adjustbox}")
        return out
    out: list[str] = []
    for n, idx in enumerate(groups):
        if n:
            out.append(r"\par\medskip")
        colspec = "".join(spec[j] for j in idx)
        if len(groups) > 1:
            out += [r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}" + colspec + "}"]
        else:
            out += [r"\begin{adjustbox}{max width=\linewidth}\begin{tabular}{" + colspec + "}"]
        out += [r"\toprule", " & ".join(header[j] for j in idx) + r" \\", r"\midrule"]
        out += [r if isinstance(r, str) else " & ".join(r[j] for j in idx) + r" \\" for r in rows]
        out.append(r"\bottomrule\end{tabular*}" if len(groups) > 1 else r"\bottomrule\end{tabular}\end{adjustbox}")
    return out


def block(header: list[str], rows: list[list[str] | str], cols: str, groups: list[list[int]] | None = None,
          narrow_groups: list[list[int]] | None = None, narrow_cols: str | None = None, narrow_sep: str | None = None,
          narrow_merge: bool = False) -> list[str]:
    """panels(), with a different layout in the narrow text block when narrow_* is given: other panels, column
    specification, column separation, or panels merged into one tabular so that their columns line up."""
    wide = panels(header, rows, cols, groups)
    if not (narrow_groups or narrow_cols or narrow_sep or narrow_merge):
        return wide
    narrow = panels(header, rows, narrow_cols or cols, narrow_groups or groups, merge=narrow_merge)
    if narrow_sep:
        narrow = [rf"\setlength{{\tabcolsep}}{{{narrow_sep}}}%"] + narrow
    return [r"\byvenue{%", *wide, "}{%", *narrow, "}"]


def longtable(caption: str, label: str, header: str, ncols: int, rows: list[str], cols: str, size: str,
              landscape: str | None = None, breakable: bool = True, narrow_cols: str | None = None) -> list[str]:
    """A longtable whose later pages repeat the header with a continuation line and whose breaks say that it continues.
    header: the header row(s) without rules; rows: complete rows. landscape: None, or 'both' / 'narrow' to set the table on
    landscape pages in every version / only in the narrow text block. breakable=False: the rows end with \\* so the
    table never breaks, and it carries no continuation lines."""
    if breakable:
        heads = [r"\toprule " + header + r" \\ \midrule\endfirsthead",
                 rf"\ltcontinued{{{ncols}}}\toprule " + header + r" \\ \midrule\endhead",
                 rf"\ltcontinues{{{ncols}}}\endfoot",
                 r"\bottomrule\endlastfoot"]
        tail = []
    else:
        # empty \endhead: if the page breaks just before the table, nothing is repeated at the top of the next page
        heads = [r"\toprule " + header + r" \\ \midrule\endfirsthead", r"\endhead"]
        tail = [r"\bottomrule"]
    begin = r"\begin{longtable}{" + cols + "}"
    if narrow_cols:
        begin = rf"\byvenue{{{begin}}}{{\begin{{longtable}}{{{narrow_cols}}}}}"
    body = [
        "{" + size + begin,
        r"\caption{" + caption + r"}\label{" + label + (r"}\\" if breakable else r"}\\*"),
        *heads,
        *rows,
        *tail,
        r"\end{longtable}}",
    ]
    if landscape == "both":
        body = [r"\begin{landscape}"] + body + [r"\end{landscape}"]
    elif landscape == "narrow":
        body = [r"\byvenue{}{\begin{landscape}}"] + body + [r"\byvenue{}{\end{landscape}}"]
    return body
