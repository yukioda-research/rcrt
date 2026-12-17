# RCRT: code and aggregate results

- Article: Beyond Numerical Accuracy: Assessing the Temporal Resolution of LLM Recall in Government Bond Yields
- Authors: Yuki Oda, Kiyoshi Izumi
- Corresponding author: Yuki Oda, Department of Systems Innovation, School of Engineering, The University of Tokyo
  (yukioda@g.ecc.u-tokyo.ac.jp)

## Contents

- `experiments/`: scoring, calibration and analysis code, the sampling manifests, and `reference_fetch.py`.
- `results/`: the aggregate results from which every table, figure and reported number is generated.
- `manuscript/shared/`: the table and figure generators.
- `inputs/` (when present): for each answer store, the sampled dates (`truth.json`), the prompts, and the parsed
  model answers. Closed-model rows hold the local question id, validity, the numerical value, the model identifier,
  the finish state and the local batch label. Open-weight rows hold the local question id, the answer string that
  the scoring rule reads (empty when the response has no readable answer), the finish state and the pinned weights.
  No reasoning-channel or other free text is kept.
- `manifest.json`: SHA-256 of every file, the SHA-256 of its source, and the changes made to each copy.
- `LICENSE`: the MIT License, for the code and the aggregate results.

Not included: the reference yield series (apart from the two 21-day example blocks plotted in one figure, in
`results/rcrt-figure-blocks-20261111.json`), raw provider responses, request and batch identifiers, cost ledgers,
credentials and the manuscript PDF. The figure file pairs 21 reference yields with 21 model answers for each of
Japan and the United States. The manifest flag `parsed_model_answers_included` refers only to the separate
answer stores, which omit reference values and individual errors. The example values are from the
Ministry of Finance, Japan (JGB interest rate information)
and from the Board of Governors of the Federal Reserve System (H.15 release, series DGS10, retrieved from FRED,
Federal Reserve Bank of St. Louis); they are reproduced under the terms of those sources (Public Data License 1.0
of the Government of Japan; public-domain information of the Board) and are not covered by `LICENSE`.

Euronext Paris administers the French TEC 10 index. This repository does not distribute its values.
Readers who obtain them through Banque de France Webstat must follow the
[Webstat terms (section 2)](https://webstat.banque-france.fr/fr/mentions-legales/).
Redistribution, sublicensing and commercial use of the index values require prior written permission
from Euronext Paris. The MIT License does not cover third-party reference data.

## 1. Check without any data

Python 3.12 and NumPy 2 are required. `python smoke.py` scores a synthetic series against itself and checks unit
slopes and the above-weekly label. It does not reproduce a result of the paper.

## 2. Regenerate all tables and figures from the aggregates

`python make_tables.py` writes every table, figure and number macro of the paper and the supplement to
`manuscript/shared/tables/` from `results/` alone.
It also writes the complete grids by condition that the supplement summarizes and does not print:
`cal_full.tex` (calibration rates by country and noise level), `critical_nulls_full.tex` (stress-test rates with
Wilson intervals), `power_grids.tex` (detection rates at every power-floor grid point), `country_contrasts.tex`
(paired contrasts for all models, country pairs and coefficients), `shift_recent_controls.tex` (alternative shift
windows, post-boundary and recent blocks), `rounding_ablation.tex` (profiles at every rounding step), and
`subperiod_variation.tex` with `subperiod_profiles_full.tex` (subperiod residual variation and profiles).
`python manuscript/shared/control_warnings.py results/encompassing-main-20261114.json` prints the
28 primary control warnings (null marks an untested cell).

## 3. Retrieve the reference series and re-score the answers

Re-scoring needs `inputs/` (the sampled dates, the prompts and the parsed model answers). A copy without `inputs/`
holds no model answers apart from those of one model in the two example blocks; the parsed answers are available
from the corresponding author on reasonable request, and `rescore.py` stops when `inputs/` is absent. Retrieving
the reference series does not need `inputs/`.

Readers can reconstruct the four reference series using data from the sources below:

    python experiments/reference_fetch.py fetch --output NEW_REFERENCE_DIR --webstat-key-env WEBSTAT_API_KEY

Japan, the United States and Germany need no key. The French series (TEC 10; its Webstat page gives the source as
EURONEXT) requires a free Banque de France Webstat key
(named through an environment variable), or `--fr-csv FILE` with a CSV exported from the series page. The German
reference is a 10-year par yield computed from the Bundesbank zero-coupon term structure; the formula is in the
script. The script compares the rebuilt series with value digests of the fixed inputs (per series and calendar
year, six decimals) and reports the years that differ. The SHA-256 of the original file in
`experiments/resolution-manifest.json` cannot be reproduced, because that file also recorded local provenance.

    python rescore.py --reference NEW_REFERENCE_DIR/daily4.json --output NEW_OUTPUT_DIR

re-scores the seven primary models and the later-acquired model with the unmodified scoring code and lists every
number that differs from `results/`. `--steps score,gpt55,critical,revision` adds the stress tests, simultaneous
bands and the revision analyses (long-running). The synthetic calibration is re-run with
`python reproduce_fixed.py --inputs DIR --output NEW_DIR`, where DIR holds the four original fixed input files;
it checks their SHA-256 and therefore needs the original reference file. The answers of the Japanese-prompt,
repeated-generation, series-label and additional-date runs are in `inputs/` (when present) with their scoring code in
`experiments/`; those runs are not wired into `rescore.py`.

The `code_sha256` fields in `results/` identify the scoring code at the time each result was computed. The scoring
code supplied here includes a later numerical correction of the rank tolerance and round-off handling; re-scoring
with it reproduces every reported label and every coefficient at the displayed precision.

## Changes to the copied files

Local paths and direct revision identifiers in metadata are replaced with placeholders, and one unused local
data path in `resolution.py` is replaced; formulas, scoring rules and expected hashes are unchanged.

The code and its comments refer to the authors' working records (issue numbers such as `#297`, decision records
such as `ADR 0076`) and to a store directory under the home directory. `rescore.py` creates that directory under a
private home of its own, so neither is needed to follow the steps above.

`experiments/revision_analyses.py`, `experiments/revision-plan-20261116.md` and
`results/revision-20261116-checked.json` carry neutral names in place of their working names, and references to
working names in the other files are replaced in the same way; `manifest.json` marks each file changed this way.
The pre-specification documents in `experiments/` (`*-plan-*.md`) are in Japanese. Two are copied unchanged. In
`revision-plan-20261116.md` three lines are changed by the renaming, so its SHA-256 differs from the `spec_sha256`
stored in `results/revision-20261116-checked.json`.
