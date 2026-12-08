"""Rebuild and verify the four reference yield series from their public sources (standard library only).

The package does not redistribute the reference series. This script retrieves them from the official sources,
rebuilds the common-calendar file that the scoring code reads, and compares it with the value digests shipped in
reference-digests.json. It never contacts a model provider and never writes outside the --output directory.

  fetch  --output DIR [--fr-csv FILE | --webstat-key-env NAME]   download, rebuild DIR/daily4.json, then verify
  verify --reference FILE                                        compare an existing daily4.json with the digests
  digest --reference FILE                                        print the digests of a daily4.json (maintainers)

Sources and definitions
  JP10Y  Ministry of Finance, Japan: 10-year column of the JGB yield-curve CSV (historical and current files).
  US10Y  Board of Governors of the Federal Reserve System (H.15), series DGS10, retrieved from FRED.
  DE10Y  Deutsche Bundesbank: zero-coupon term structure of listed Federal securities (BBSIS, residual maturities
         0.5 and 1-10 years plus 1.5 and 2.5 years). The reference is the 10-year par yield with semiannual coupons
         computed from those rates: discount factors exp(-z t) on the half-year grid, with linear interpolation of
         z between the published maturities, and par = 2 (1 - d_10) / sum(d).
  FR10Y  Banque de France Webstat: FM.D.FR.EUR.FR2.BB.FRMOYTEC10.HSTA (TEC 10; the series page gives
         its source as EURONEXT). Webstat requires a free API key;
         pass the name of the environment variable that holds it, or a CSV exported from the series page.

The file is restricted to observation days common to the four series between FIRST and LAST. Sources revise and
extend their files, so a mismatch is reported per series and calendar year rather than repaired; the hash of the
original file is not reproducible because that file also records local provenance.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import io
import json
import math
import os
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

FIRST, LAST = "2010-01-04", "2026-11-06"
SERIES = ("JP10Y", "US10Y", "DE10Y", "FR10Y")
DIGESTS = Path(__file__).resolve().parent / "reference-digests.json"
MOF = ("https://www.mof.go.jp/english/policy/jgbs/reference/interest_rate/historical/jgbcme_all.csv",
       "https://www.mof.go.jp/english/policy/jgbs/reference/interest_rate/jgbcme.csv")
FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS10&cosd=2010-01-01&coed=2026-11-30"
BBK = "https://api.statistiken.bundesbank.de/rest/data/BBSIS/D.I.ZST.ZI.EUR.S1311.B.A604.{code}.R.A.A._Z._Z.A"
BBK_GRID = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0)
WEBSTAT = "https://webstat.banque-france.fr/api/explore/v2.1/catalog/datasets/observations/exports/csv"
FR_KEY = "FM.D.FR.EUR.FR2.BB.FRMOYTEC10.HSTA"


def get(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "reference-fetch/1.0"})
    with urllib.request.urlopen(req, timeout=120) as r:
        raw = r.read()
    time.sleep(1.0)
    for enc in ("utf-8-sig", "cp932", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"undecodable response: {url}")


def iso(text: str) -> str | None:
    text = text.strip()
    for fmt in ("%Y-%m-%d", "%Y/%m/%d"):
        try:
            return dt.datetime.strptime(text, fmt).date().isoformat()
        except ValueError:
            continue
    return None


def number(text) -> float | None:
    try:
        v = float(str(text).strip())
    except ValueError:
        return None
    return v if math.isfinite(v) else None


def fetch_jp() -> dict[str, float]:
    out = {}
    for url in MOF:
        rows = list(csv.reader(io.StringIO(get(url))))
        head = next(i for i, r in enumerate(rows) if r and r[0].strip() == "Date")
        col = [c.strip() for c in rows[head]].index("10Y")
        for r in rows[head + 1:]:
            d = iso(r[0]) if r else None
            v = number(r[col]) if d and len(r) > col else None
            if d and v is not None:
                out[d] = v
    return out


def fetch_us() -> dict[str, float]:
    rows = list(csv.reader(io.StringIO(get(FRED))))
    return {d: v for d, v in ((iso(r[0]), number(r[1])) for r in rows[1:] if len(r) > 1) if d and v is not None}


def bbk_code(maturity: float) -> str:
    whole, frac = int(maturity), maturity - int(maturity)
    if frac == 0:
        return f"R{whole:02d}XX"
    return "R005X" if whole == 0 else f"R{whole}5XX"


def interpolate(curve: dict[float, float], t: float) -> float:
    if t in curve:
        return curve[t]
    ms = sorted(curve)
    if not ms[0] < t < ms[-1]:
        raise KeyError(t)
    hi = next(m for m in ms if m > t)
    lo = ms[ms.index(hi) - 1]
    return curve[lo] + (curve[hi] - curve[lo]) * (t - lo) / (hi - lo)


def par_yield(curve: dict[float, float], tenor: float = 10.0, freq: int = 2) -> float:
    dfs = [math.exp(-interpolate(curve, i / freq) / 100.0 * i / freq) for i in range(1, int(round(tenor * freq)) + 1)]
    return freq * (1.0 - dfs[-1]) / sum(dfs) * 100.0


def fetch_de() -> dict[str, float]:
    spot: dict[float, dict[str, float]] = {}
    for m in BBK_GRID:
        url = BBK.format(code=bbk_code(m)) + "?" + urllib.parse.urlencode(
            {"startPeriod": "2010-01-01", "endPeriod": "2026-11-30", "format": "csv", "lang": "en"})
        rows = list(csv.reader(io.StringIO(get(url))))
        spot[m] = {d: v for d, v in ((iso(r[0]), number(r[1])) for r in rows if len(r) > 1) if d and v is not None}
    out = {}
    for d in sorted(set().union(*[set(s) for s in spot.values()])):
        try:
            out[d] = par_yield({m: s[d] for m, s in spot.items() if d in s})
        except KeyError:
            continue
    return out


def parse_fr(text: str) -> dict[str, float]:
    rows = list(csv.DictReader(io.StringIO(text), delimiter=";"))
    if not rows or "obs_value" not in rows[0] or "time_period_start" not in rows[0]:
        raise SystemExit("FR10Y: the CSV needs the Webstat columns time_period_start and obs_value (semicolon-separated)")
    return {d: v for d, v in ((iso(r["time_period_start"][:10]), number(r["obs_value"])) for r in rows) if d and v is not None}


def fetch_fr(key: str) -> dict[str, float]:
    q = urllib.parse.urlencode({"refine": f'series_key:"{FR_KEY}"', "lang": "en", "apikey": key,
                                "where": "time_period_start >= date'2010-01-01' and time_period_end <= date'2026-11-30'"})
    return parse_fr(get(WEBSTAT + "?" + q))


def build(vals: dict[str, dict[str, float]]) -> dict:
    days = sorted(d for d in set.intersection(*[set(vals[k]) for k in SERIES]) if FIRST <= d <= LAST)
    meta = {k: {"source": "retrieved from the public source by reference_fetch.py", "rows": len(vals[k])} for k in SERIES}
    return {"meta": meta, "days": days, **{k: [vals[k][d] for d in days] for k in SERIES}}


def digests(ref: dict) -> dict:
    """SHA-256 of 'date,value' lines (six decimals) per series and calendar year, and of the day list."""
    for k in SERIES:
        if len(ref[k]) != len(ref["days"]) or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in ref[k]):
            raise SystemExit(f"{k}: one finite number per observation day is required")
    if ref["days"] != sorted(set(ref["days"])):
        raise SystemExit("observation days must be unique and sorted")
    out = {"days": hashlib.sha256("\n".join(ref["days"]).encode()).hexdigest(), "n_days": len(ref["days"]), "series": {}}
    for k in SERIES:
        years: dict[str, list[str]] = {}
        for d, v in zip(ref["days"], ref[k]):
            years.setdefault(d[:4], []).append(f"{d},{v:.6f}")
        out["series"][k] = {y: hashlib.sha256("\n".join(rows).encode()).hexdigest() for y, rows in sorted(years.items())}
    return out


def verify(ref: dict) -> bool:
    want, got = json.loads(DIGESTS.read_text()), digests(ref)
    ok = got["days"] == want["days"]
    print(f"common observation days: {got['n_days']} (expected {want['n_days']}) {'match' if ok else 'DIFFER'}")
    for k in SERIES:
        bad = [y for y in want["series"][k] if got["series"][k].get(y) != want["series"][k][y]]
        ok &= not bad
        print(f"{k}: {'all years match' if not bad else 'years that differ: ' + ', '.join(bad)}")
    print("PASS: the reference equals the fixed inputs of the paper to six decimals" if ok else
          "FAIL: the retrieved reference differs from the fixed inputs; scores computed from it are not a reproduction")
    return ok


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch"); f.add_argument("--output", required=True, type=Path)
    g = f.add_mutually_exclusive_group(required=True)
    g.add_argument("--fr-csv", type=Path); g.add_argument("--webstat-key-env")
    for name in ("verify", "digest"):
        sub.add_parser(name).add_argument("--reference", required=True, type=Path)
    a = p.parse_args()
    if a.cmd == "fetch":
        if a.output.exists():
            p.error("output directory must be new")
        if a.webstat_key_env and not os.environ.get(a.webstat_key_env):
            p.error(f"environment variable {a.webstat_key_env} is empty")
        fr = parse_fr(a.fr_csv.read_text(encoding="utf-8-sig")) if a.fr_csv else fetch_fr(os.environ[a.webstat_key_env])
        ref = build({"JP10Y": fetch_jp(), "US10Y": fetch_us(), "DE10Y": fetch_de(), "FR10Y": fr})
        a.output.mkdir(parents=True)
        (a.output / "daily4.json").write_text(json.dumps(ref))
        sys.exit(0 if verify(ref) else 1)
    ref = json.loads(a.reference.read_text())
    if a.cmd == "digest":
        print(json.dumps(digests(ref), indent=1))
    else:
        sys.exit(0 if verify(ref) else 1)


if __name__ == "__main__":
    main()
