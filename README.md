# Terrain dependence of heart-rate-based VO2max estimates

Code and result files of the article *"Terrain dependence of heart-rate-based estimates of maximal
oxygen uptake: a within-runner field test on public recordings, with checks against open laboratory
data"* (J. A. García, R. Rodriguez-Sánchez and J. Fdez-Valdivia, University of Granada), a
preprint (version 2, December 2026; not peer reviewed). Its PDF and LaTeX sources are in
`report/terrain/`.

**Release `v2.0.0`** is the code of that article. It is a new analysis and lives in `terrain/`:

- the within-runner field test now uses **every valid run of every runner** of the FitRec
  (Endomondo) dataset (81,215 runs of 830 runners); the subset analysed in the earlier releases
  (9,962 runs of 158 runners) is reported next to it, and so are the runners it left out;
- the selection of runs is reported step by step, with comparisons of what is included and
  excluded, results runner by runner, by grade within the run, and for the runs that have no flat
  run close in time;
- the two assumptions of the heart-rate–speed method (a fixed oxygen cost of running, and equal
  fractions of heart-rate reserve and oxygen-uptake reserve) are checked against **measured oxygen
  uptake** in three open laboratory datasets;
- regression models trained on two of those datasets (`lab_ceiling.py`) bound what an estimator
  can reach with the inputs of a watch, and what it reaches once the runner's oxygen cost is known;
- the article no longer contains the simulation or the ASCENT estimator. Their code is unchanged
  in `ascent/` and `experiments/` (releases `v1.0.0` to `v1.2.0`, described below).

**What the code does and does not show.** The field test compares the estimate from a run with the
estimates from the same runner's flat runs. It measures whether an estimator depends on terrain;
it does not measure accuracy, because no VO2max was measured in those runners. The four
"reconstructions" follow the publicly described heart-rate–speed principle with settings that are
our own choices; they are not any manufacturer's algorithm.

## The terrain test (`terrain/`, release v2.0.0)

```
terrain/
  s0_convert.py     optional: memory-mappable copies of the FitRec extract (less memory with many workers)
  s1_windows.py     one pass over every running workout: descriptors and 30-s window statistics
  core.py           classes, selection criteria, heart-rate anchors, the four reconstructions
  s2_estimates.py   estimates of every reconstruction for every run (and the variants of the robustness checks)
  s3_field.py       every field analysis (two-level bootstrap in `boot`) and the public table of runs
  s4_controls.py    thinning experiment on the finely sampled runs (and a flat-against-flat comparison kept for reference)
  lab_common.py, lab_dublin.py, lab_malaga.py, lab_brillkram.py
                    checks against measured oxygen uptake in three open laboratory datasets
  lab_ceiling.py    estimators trained on the two level datasets, cross-validated by athlete (needs scikit-learn)
  lab_ceiling_report.py
                    macros, tables and figure of those estimators (called by s5_figures.py and s6_tables.py)
  s7_checks.py      checks on how far the results can be read: placebo with flat runs, spread between runners,
                    altitude, what the validity rules remove by grade, other thresholds and stays
  s5_figures.py     figures
  s6_tables.py      every number (report/terrain/numbers.tex) and table (report/terrain/tables/) of the article
results/terrain/
  field/            result files of the field test (CSV, JSON), including analysis_runs.csv
  lab/              summaries of the laboratory checks and of the trained estimators
  figures/          the figures of the article (PDF)
report/terrain/     the preprint (PDF and LaTeX sources), with the number macros and LaTeX tables written by s6_tables.py
```

`results/terrain/field/analysis_runs.csv` has one row per valid run (81,215 rows): the identifiers
of the workout and of the user in FitRec, sex and sport as stated in the dataset, duration,
distance, climbing, sample spacing, terrain and climbing class, membership of the earlier subset,
the runner's HRmax anchor and, for each reconstruction, the estimate, the number of valid windows,
the number of flat comparators within ±30 days and the terrain-associated difference. It holds no
time series and no positions. The main table of the article can be recomputed from it.

### Data (not included)

| Dataset | Where | Put it in |
|---|---|---|
| FitRec / Endomondo (Ni, Muhlstein & McAuley 2019), `endomondoHR.json.gz` | https://cseweb.ucsd.edu/~jmcauley/datasets.html | run `tools/filtrar_fitrec.py`, move its output to `data/fitrec/` |
| Graded incremental tests, Dublin (Donne et al. 2024), `data_v2.zip` | https://doi.org/10.5281/zenodo.10841412 | unzip to `data/lab/dublin/` (so that `data/lab/dublin/data/Data_Summary.xlsx` exists) |
| Treadmill maximal tests, Málaga (Mongin et al. 2021), version 1.0.1 | https://doi.org/10.13026/7ezk-j442 | unzip to `data/lab/malaga/` |
| Walking and running on inclines (Brill & Kram 2020), `data.xlsx` | https://doi.org/10.5281/zenodo.4397482 | `data/lab/data.xlsx` |

Other locations can be given with the environment variables `FITREC_DIR`, `LAB_DIR` and
`TERRAIN_OUT` (see the head of each script). None of these datasets is redistributed here; please
cite their authors. The per-test files that the laboratory scripts write are not in the repository
either; they are rebuilt by running the scripts.

### Reproducing the article

From the folder `terrain/` (about 25 min on a 16-core computer; most of it is the bootstrap of `s3_field.py`; `s5_figures.py` needs the output of `s7_checks.py`):

```
python s0_convert.py          # optional
python s1_windows.py 12       # 12 worker processes
python s2_estimates.py
python s3_field.py 12
python s4_controls.py 12
python s7_checks.py
python lab_dublin.py && python lab_malaga.py && python lab_brillkram.py
python lab_ceiling.py         # about 10 min; after lab_dublin.py and lab_malaga.py
python s5_figures.py
python s6_tables.py
```

Seeds are fixed. Requirements: Python ≥ 3.10, numpy, scipy, pandas, matplotlib, openpyxl
(and scikit-learn for `lab_ceiling.py`).
`s2_estimates.py check` compares the estimates with those of `ascent.estimators.reconstruction`
(the code of the earlier releases) on a sample of runs; they are identical. In the earlier subset,
`s3_field.py` reproduces the differences of release `v1.2.0`. `s5_figures.py`, run on its own, uses
plain matplotlib settings; the figures of the article were drawn with the same functions under a
house style, so fonts and spacing differ slightly.

The top climbing class is written "≥40 m/km" in the article; the result files keep the internal
key `>40` for it. The set called "original subset" in the article has the key `design` in the
result files, and "all valid runs" the key `all`.

---

# Earlier releases (v1.0.0 to v1.2.0): simulation and the ASCENT estimator

The rest of this file describes the code of the earlier version of this work, *"Terrain dependence
of heart-rate-based VO2max estimates: a laboratory-free within-runner field test, simulated
mechanisms and a proof-of-concept estimator"*, and of its preprint (`report/arxiv.tex`,
`report/arxiv.pdf`). That code is kept unchanged. ASCENT is a proof of concept, not a validated
estimator; the preprint is an earlier text whose stronger wording the later versions withdraw.

**Releases.** `v1.0.0` is the code of the original submission, `v1.1.0` that of the first revision
and `v1.2.0` that of the second revision. The estimators and their settings are identical in the
three. The first revision added analyses (bootstrap intervals, counts, comparators, common set,
heart-rate anchors, sample spacing, decomposition of v2, equivalence), redrawn figures and new
tables. The second added the runs that enter the matched comparison, the separation of the
arithmetic and eligibility effects of HRmax, the counts behind the decomposition, the within-runner
slope of every configuration of ASCENT, the session-to-session spread on common flat runs, the
contribution of the simulated mechanisms to the difference between terrains, an indicative
sample size, and a check of the records that the dataset stores more than once
(`fitrec_duplicates.py`: 221 of the 9962 selected records repeat another record of the same
session; without them no trimmed mean changes by more than 0.15 ml/kg/min). Every two-level bootstrap interval of a trimmed mean now uses 2000 resamples (some robustness rows used 500 in
`v1.1.0`); no point estimate changed. The top climbing class is labelled ">=40 m/km" in the article
(it always included 40); the result files keep the internal key `>40` for it.

ASCENT (Altitude-, Slope- and Cardiac-kinetics-corrected Estimation with uNcertainty-weighted
Tracking) estimates VO2max from the signals a GPS sports watch records (time, heart rate, GPS
distance, barometric altitude, cadence) plus the user's resting and maximal heart rate. It
models gait-specific grade cost on the 3-D path, first-order HR kinetics, an HR-equivalent
descent cost, altitude and cardiac drift, weights every minute by an explicit error budget,
and tracks fitness across sessions with a (race-aware) Kalman filter.

## Layout

```
ascent/
  physiology.py     cost models (Minetti 2002 rescaled to ACSM), Strava-like HR grade factor, altitude
  simulate.py       data-generating model: courses, runners, pacing, physiology, sensors
  estimators.py     reconstructions of the HR-speed method, ASCENT (v1, v2), Kalman / race-aware trackers
  strava.py         loader for the case-study Strava streams
  fitrec.py         loader for the FitRec extract (tools/filtrar_fitrec.py)
  io.py             readers for .fit (needs fitdecode), .tcx, .gpx and Strava-stream .json files
  cli.py            command-line tool: analyse exported activities, keep a tracked value
experiments/
  run_sim.py        main comparison, ablation, sensitivity, longitudinal, structural mismatch
  attribution.py    mechanism attribution (switch one mechanism off at a time)
  run_real.py       case study on Strava activities (frozen ASCENT configuration)
  real_sensitivity.py  case study: confidence intervals, terrain-prior and HRmax sensitivity
  figures.py        all figures;   make_tables.py   LaTeX tables + number macros
  fitrec_describe.py, fitrec_run.py, fitrec_analysis.py, fitrec_diag.py, fitrec_v2.py
                    within-runner field test on the FitRec (Endomondo) dataset (original submission)
  fitrec_revision.py, fitrec_revision_analysis.py
                    analyses added in the first revision: bootstrap intervals, counts, comparators,
                    common set, heart-rate anchors, sample spacing, decomposition of v2, equivalence
                    (the two-level bootstrap, with shared comparators, is the function `boot`)
  fitrec_revision2_analysis.py, fitrec_duplicates.py
                    analyses added in the second revision: runs that enter the matched comparison,
                    arithmetic and eligibility effects of HRmax, within-runner slopes of every
                    configuration, spread on common flat runs, two-level vs runner-only bootstrap,
                    mechanism contributions to the difference between terrains, indicative sample size
  sim_v2.py, sim_sampling.py
                    simulation replay of v2, and of the field recording conditions
  fitrec_figures.py, make_tables_rev.py, make_tables_rev2.py
                    figure and tables of the revised article (numbers_rev.tex, numbers_rev2.tex,
                    tables/tab_r1_*.tex, tables/tab_r2_*.tex)
  common.py, figstyle.py
tests/              sanity tests (physiology values, recovery in idealised worlds, file readers)
results/            result files (pickles/CSVs) and frozen_ascent_config.json
tools/              filtrar_fitrec.py (FitRec extraction) and session-specific helpers
report/             preprint (arxiv.tex, arxiv.pdf), number macros (numbers.tex, numbers_rev.tex, numbers_rev2.tex), tables, figures
```

## Versions

- **v1**: the configuration frozen after the simulation study, before any field data were seen.
- **v2** (default in the command-line tool; `es.ascent_v2`): fixed 55-s HR lag, climbing-based
  terrain prior when the surface is unknown (`surface_class="auto"`), tighter drift prior, and no
  speed-based walking labels when cadence is missing. Chosen on half of the Endomondo runners and evaluated once on the
  other half, which is not a fully independent sample (the diagnosis that motivated the changes
  used runs of all runners). Its effect on the field test comes from the climbing-based
  prior, a correction tied to the same variable that defines the classes of the test; with it the
  estimate of v2 rises with climbing (within-runner slope of about +0.9 ml/kg/min per 10 m/km).
  `es.ascent(...)` with default `AscentConfig()` is still v1, so every earlier result reproduces.

## Run it on your own activities

Export the activity from Garmin Connect (gear icon → *Export Original* gives a .zip with the
.fit file, which can be passed as is; *Export to TCX* / *Export to GPX* also work) and run, from
this folder (the one that contains `ascent/`):

```
pip install numpy scipy pandas fitdecode          # fitdecode only for .fit files
python3 -m ascent.cli 20441234567.zip --hr-rest 50 --hr-max 185 --history my_vo2max.csv
python3 -m ascent.cli race.fit --hr-rest 50 --hr-max 185 --race --history my_vo2max.csv
```

For each file it prints the ASCENT estimate with its uncertainty, the fitted HR lag and drift,
where the information came from (climbs, flats, descents, hiking) and the four
reconstructions (the columns of the history file keep their former names, `garmin_like_*`). `--history` accumulates sessions in a CSV file and prints the value of the
race-aware Kalman tracker (mark races with `--race`, or set `race` to 1 in the CSV later).
The surface (road/trail) is read from .fit files ("Trail Run") and Garmin .gpx files; for other
files pass `--surface trail` or `--surface road` (otherwise v2 infers a terrain prior from the
climbing of the run, which misjudges hilly roads and flat trails). `--v1` runs the original
configuration. If the tool notes that recorded HR exceeds your
HRmax setting, fix HRmax first: every HR-based estimate depends on it.

## Quick use from Python

```python
from ascent import estimators as es
p = es.prep(t, hr, dist, alt, cad)                  # 1-Hz resampling and derived signals
res = es.ascent_v2(p, hr_rest=50, hr_max=185, surface_class="trail")   # es.ascent(...) = v1
print(res["vo2max"], res["sd"], res["tau"], res["drift"], res["weight_share"])

trk = es.RaceAwareTracker()                         # displayed value across sessions
for day, value, sd, is_race in sessions:
    shown = trk.update(day, value, sd, race=is_race)
```

## Reproducing the results of the earlier releases

Run the steps in this order (times on 2 CPU cores):

```
python3 -m pytest -q tests
cd experiments

# 1. Simulation (about 30 min)
python3 run_sim.py all                 # main comparison, ablation, sensitivity, longitudinal
python3 -c "import run_sim; run_sim.run_extra('ablation_matched', 150); run_sim.run_mismatch(100)"
python3 attribution.py 60              # mechanism experiment

# 2. Field test on FitRec (download endomondoHR.json.gz from the FitRec page first, ~2 GB; about 25 min)
python3 ../tools/filtrar_fitrec.py /path/to/endomondoHR.json.gz   # writes fitrec_runs_*.npz + index (move to data/fitrec/)
python3 fitrec_describe.py && python3 fitrec_run.py && python3 fitrec_analysis.py && python3 fitrec_diag.py

# 3. ASCENT v2: development half, test half, simulation replays
python3 fitrec_v2.py dev && python3 fitrec_v2.py test v1 TAD && python3 sim_v2.py main 300 && python3 sim_v2.py mismatch 100

# 4. Analyses added in the two revisions (about 30 min; the bootstrap takes most of it)
python3 fitrec_revision.py && python3 fitrec_revision_analysis.py && python3 sim_sampling.py
python3 fitrec_revision2_analysis.py   # needs the output of fitrec_revision_analysis.py
python3 fitrec_duplicates.py           # repeated records: counts and the test without them

# 5. Figures, then tables and number macros (after all the steps above)
python3 figures.py main example attribution ablation sensitivity longitudinal
python3 fitrec_figures.py
python3 make_tables.py && python3 make_tables_rev.py && python3 make_tables_rev2.py

# Optional: case study on the authors' own activities (data not public; not part of the article)
# python3 run_real.py && python3 real_sensitivity.py && python3 real_v2.py && python3 figures.py real
```

`report/numbers*.tex` and `report/tables/` are committed, so the numbers quoted in the article can be
checked without re-running the experiments (`results/*.pkl` are not in the repository; the CSV and
JSON summaries are). The preprint rebuilds with `cd report && pdflatex arxiv.tex` (three passes).

Seeds are fixed. Requirements: Python ≥ 3.10, numpy, scipy, pandas, matplotlib (pytest for tests;
fitdecode to read .fit files).

## Caveats

The reconstructions (`es.reconstruction`, formerly `es.garmin_like`, which remains as an alias)
follow the public description of a proprietary method; no numerical setting of any production
algorithm is public, and every setting here is our own choice. The simulation encodes
literature-based assumptions and shares functional forms with ASCENT, so its results are
conditional on them. No VO2max was measured: the field test shows dependence on terrain, not
accuracy.

`data/fitrec/` (the FitRec extract) is not included: the dataset's authors ask that it is not
redistributed (academic use only; cite Ni, Muhlstein & McAuley, WWW 2019).

`data/strava/` (the authors' own activities, used only in an internal case study) is not part of
the repository; `run_real.py`, `real_sensitivity.py` and `real_v2.py` need it and are kept for
completeness.

## License

MIT (see `LICENSE`). If you use this code, please cite the article (see `CITATION.cff`).
