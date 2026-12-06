# Reproducibility

This note describes what can be checked with this repository alone, what needs
a CRSP licence, and the conventions the reported numbers rest on. The
paper-to-script map is in `README.md`.

## Checks that need no licence

**Run configurations.** The resolved configuration of every production run is
in `release/run_configs/`, and `release/config_hashes.csv` records its SHA-256
fingerprint. Local paths were replaced in 38 of the 240 configurations before
release; for those rows the index gives both the original and the released
digest and names the fields that changed.

```bash
uv run python scripts/analysis/config_fingerprints.py --verify-preimages
```

This re-hashes all 240 configurations using only files in this repository.

**Tests.**

```bash
uv sync --extra dev
uv run pytest tests/ -m "not slow and not gpu and not network"
```

The suite has 33 modules. The point-in-time alignment tests
(`tests/data/test_alignment.py`) matter most: any look-ahead in label
construction would invalidate every downstream number.

**Evidence tables.** `results/tables/` holds the tables the paper's results are
read from. The exceptions are the panel-construction counts (914 membership
spells, 411 of them missing from a present-day constituent list, 31 corrected
links for 23 firms), panels (a) and (b) of Figure S1 and block (b) of Table S1.
These come from the CRSP-derived membership and link files, which
`scripts/ingest_wrds.py` rebuilds. The tables are aggregate statistics and
contain no licensed per-row values. Many analysis scripts check the tables they
read against the values recorded when the analysis was first run, and stop if
the two disagree.

**Dated specification records.** `configs/prereg_*.md`,
`configs/pretest_evaluation_protocol.md` and `configs/hpo_arm.yaml` fix the
membership and decision rule of the later audit families (ASHA tuning of
FinBERT, the Llama-3.1-70B three-run average, the Mistral-Small-24B and
Gemma-3-27B probes, the Llama-3.1-70B date-and-ticker probe, omnibus and
item-code control for the 8-K residual, masking and long-form swap, mechanism
test, range-based and public-price
labels, MAEC, elicitation fairness) before their statistics were
computed. Amendments carry their own date and reason. The earlier learning-rate
sweep was scored on test before the tuning record existed, and the Yi-1.5-34B,
Phi-4 and single-run Llama-3.1-70B probes predate the records. The git tags
that pinned the records in the working repository are listed in
`release/tag_manifest.txt`. The records here are English translations of the
records as last revised. A section added after a record's last tag carries its
own date and states that it was written after the statistics. Labels and
attributions from the internal review were replaced with neutral wording. The
motivations taken from it are paraphrased. No specified field was changed.
Three copies also carry bracketed release notes, marked as such
(`configs/prereg_maec_audit.md`, `configs/prereg_elicitation_fairness.md` and
`results/HPO_ARM_SPEC.md`). `README.md` lists the evidence tables that keep a
record's references to the paper's wording.

**Analysis history and post hoc analyses.** Holm correction, the label-shuffle
placebo and recalibrated HAR were specified first. An internal review then
added day clustering, the firm-identity reference and the price pool, and
replaced single-seed text forecasts by three-seed averages, which raised the
count against recalibrated HAR from 29 to 38 cells. The three references and
the rule that a cell must pass all three were set before the dated records and
are not covered by them. The day weighting of effect sizes, the
validation-boundary purge, the learnable power design, the extension of the
power calibration to gains of 2–5%, the unit diagnostics and the
alternative-specification counts, including the Holm correction of the
zero-text comparisons, are post hoc. The per-cell power calibration has no
dated record either. Only the injection grid of the pooled test over all 69
cells is fixed in one (section D of `configs/prereg_residual_family_audit.md`).

**Generations.** `release/raw_generations/` holds 556,992 prompted-model outputs
as stored by the inference code, with the parsed forecasts. The inference code
(`run_inference.py`) stores the first 2,000 characters of each output and parses
the forecasts from the full output. In 17 of the 18 directories every output is
shorter than that, so the step from raw string to numeric forecast can be
checked row by row. In the reasoning-mode directory (`raw_elic_think/`), 3,924
of the 3,992 strings are cut at 2,000 characters. The final JSON answer is
missing from 3,909 of them and incomplete in 13, so only 70 rows can be checked
from the string. The prompt templates and the inference code are in
`scripts/experiments/e1_llm_forecast/`. The D4 arm's generations are not
included (see `release/raw_generations/EXCLUDED_ROWS.md`).

## What needs a licence

The price side comes from CRSP via WRDS and cannot be redistributed. No per-row
CRSP-derived value is in this repository: no daily returns, no realised-volatility
labels, no price features and no per-row predictions of the trained or price
models. The only per-row forecasts released are the parsed outputs of the
prompted models, whose prompts contain no price data.

To rebuild that layer:

1. `scripts/ingest_wrds.py`: WRDS export to membership intervals, point-in-time
   PERMNO–CIK links and the daily return store.
2. `scripts/build_dataset.py --config configs/data/full.yaml`: EDGAR fetch and
   parse, aligned to filing-by-horizon rows with their labels.
3. `scripts/train.py` or `scripts/run_matrix.py`, and
   `scripts/experiments/e1_llm_forecast/` for the prompted arms: per-run
   predictions under `results/runs/`.
4. The analysis scripts listed in `README.md`.

`release/accession_index.csv` is the exact EDGAR pull list, so anyone can
rebuild the text side; only the labels and price features need a subscription.

## What the numbers rest on

| Item | Choice | Where |
|---|---|---|
| Forecast object | for trained text models, the per-observation mean over three training seeds (2026–2028) | `scripts/analysis/m1_ensemble_primary.py` |
| Loss | squared error and variance-unit QLIKE for the standalone comparisons; volatility-unit QLIKE for the combination grid, with variance units as a sensitivity | `scripts/analysis/forecast_combination.py` (`qlike`, `se`; volatility units, used by the grid and the three references); `src/sp500vol/evaluation/metrics.py` (variance-unit QLIKE in the per-run metrics) |
| References | recalibrated HAR-RV; HAR-RV plus the log of the firm's mean validation-period volatility; a five-model price pool; all fitted on validation and frozen on test | `scripts/analysis/forecast_combination.py`, `scripts/analysis/maximal_reference_firm_control.py` |
| Test | Diebold–Mariano with the Harvey–Leybourne–Newbold small-sample adjustment | `src/sp500vol/evaluation/dm_test.py` |
| Dependence | loss differentials averaged within each trading day, then tested on the daily series | `scripts/analysis/clustered_dm.py` |
| Multiplicity | Holm within each test family, never pooled | `results/tables/holm_families.md` |
| Placebo | a genuine cell must also fail to reward a permuted copy of the text forecast | `scripts/analysis/forecast_combination.py` |
| Power | per-cell minimum detectable effects and a signal-injection calibration | `results/tables/signal_injection_power*.md` |
| Effect sizes | relative QLIKE improvement, reported both day-weighted (the estimand the tests use) and filing-weighted | `results/tables/day_weighted_effects.md` |

## Known limits

- Model checkpoints are not published. They are not needed to check any reported
  number from the committed tables.
- Rerunning the GPU arms does not reproduce their predictions bit for bit
  (batched bf16 inference and GPU training are not deterministic). Scripts that
  compare their inputs with the committed tables at machine precision will
  therefore stop on a rebuilt panel; those checks guard re-runs on the original
  predictions.
- The per-filing return-match file `results/tables/_realized_returns.parquet`
  is CRSP-derived and is not included, and the step that built it is not part
  of the released code. Its `ret_match_ok` flag is false for filings whose
  return join is unreliable because a ticker was reused or a dual-class share
  was mismatched (see `scripts/analysis/join_drop_diagnosis.py`).
  `scripts/experiments/stronger_baselines.py` writes the SHAR forecasts (arm A6)
  only for rows with a reliable match. `build_price_panel` in
  `scripts/analysis/maximal_reference_firm_control.py`, and its copy in
  `firm_fe_battery.py`, joins the five price models on the rows they share.
  Recomputing the firm-identity reference, the price pool, the all-three count
  or any analysis on the same rows therefore needs the file. Such analyses
  include the day-weighted effect sizes, the boundary purge, the power
  calibration, the variance-unit cascade, two-way clustering, the symmetric
  residual family, the four firm-mean definitions and the range-based and
  public-price variants. The
  economic-value analyses (`portfolio_econ.py`, `utility_value.py`,
  `var_backtest.py`) also read its forward returns. Many other analyses do not
  need it. Examples are the recalibrated-HAR grid (38 of 69), the standalone
  comparisons, the pooled test, the masking share, the item-code control and the
  prompted-model probes. The paper-to-script map in `README.md` marks the
  analyses that need the file. A reconstruction of the file can be checked
  against committed counts.
  `stronger_baselines.md` drops 9,042, 28,178 and 37,220 rows on the flag
  (10-K/10-Q, 8-K and both channels), and `join_drop_diagnosis.md` reports
  393,845 rows kept and 37,400 flagged. The firm-identity and price-pool
  references have median test sizes of 7,167 (10-K/10-Q) and 22,785 (8-K) rows
  per cell.
- `results/tables/join_drop_diagnosis.md` states that the QLIKE and DM tables
  never use the return join. This holds for the standalone comparisons, the
  gain over recalibrated HAR (38 of 69) and the other analyses that do not need
  the file. It does not hold for the A6 results in `stronger_baselines.md`, the
  firm-identity reference, the price pool, the all-three count and the other
  analyses on the same rows. These use only rows with a reliable match. The
  table's `ret_match_ok_only` row counts equal the test rows of those references
  in the same cells. The economic tests use the join directly, as the table
  says.
- Some arms with dated specifications were retired rather than rerun under a
  new recipe, because a rebuild did not reproduce the original predictions (the
  run environment could not be reconstructed, or GPU non-determinism) or a
  checkpoint was lost. The records are in
  `results/tables/swap_longform_retirement.md` and `results/tables/anon_arm.md`.
  These arms report no statistic from their dated specifications. A descriptive
  same-lineage annex for the B2 masking arm is in
  `results/tables/anon_annex_samelineage.md`.
- The evidence covers one market and one period: large-cap US equities, with
  test years 2022–2025. The portability panels (MAEC earnings calls, Yelp
  reviews) are reported in the tables but not redistributed. Besides the
  public downloads, the MAEC panel builder
  (`scripts/experiments/second_domain/maec_build_panel.py`) reads a call
  manifest, three CRSP extracts (S&P 1500 daily returns for 2014–2019, a
  ticker-to-PERMNO map and a gap-fill for S&P 500 firms), a price-coverage file
  and the CRSP names file. The steps that produced the manifest, the three
  extracts and the coverage file are not part of the released code.

## Compute

The fine-tuned and embedding arms (C1–C5, D1–D3) were trained on a node with
four A100-40G GPUs and used about 590 GPU-hours in total, about 255 of them for
the Longformer arm (`results/tables/cost_accuracy.md`). Prompted-LLM inference
is not included in that figure. The price and classical-text arms run on CPU.
