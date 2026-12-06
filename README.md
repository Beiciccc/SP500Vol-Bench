# SP500Vol-Bench

Code and data for the paper

> **SP500Vol-Bench: A Point-in-Time Benchmark and Identity-Controlled Audit of Disclosure-Based Volatility Forecasting**<br>
> Kun Zhang and Chunwei Xia<br>
> School of Computer Science, University of Leeds<br>
> Accepted to the AAAI-27 Main Technical Track (Montréal, February 2027). Proceedings to appear.

The technical supplement that the paper cites as "Supp. S1–S19" is
[`docs/SP500Vol-Bench_technical_supplement.pdf`](docs/SP500Vol-Bench_technical_supplement.pdf).

## Overview

When a text model beats a price-based model at forecasting stock volatility, the
gain may come from what a filing says or from which firm filed it. This
repository contains the two instruments the paper uses to tell these apart.

**The benchmark.** SP500Vol-Bench links 144,129 SEC filings (10-K, 10-Q and 8-K)
of point-in-time S&P 500 constituents, 2010–2025, to the volatility the filer
realised afterwards. Index membership is survivorship-free. Each filing gets an
effective trading day (filings made after the close roll forward to the next
session), and its label is the realised volatility over the following 5, 10 or
20 trading days. The splits are chronological: training 2010–2019, validation
2020–2021, test 2022–2025.

**The audit.** A text model is credited only for the out-of-sample QLIKE loss it
removes beyond a price reference that is fitted on the validation years and
frozen on the test years. There are three references, and a cell is credited
only if it passes all three:

1. a recalibrated HAR-RV forecast;
2. the same forecast plus one regressor, the log of the firm's mean realised
   volatility over the validation years (the firm-identity reference, which uses
   no text);
3. a pool of five classical price models (HAR-RV, SHAR, GARCH, EGARCH, ARIMA).

Inference uses Diebold–Mariano tests on day-clustered loss differentials, Holm
correction within each family of tests, a permutation placebo, and a power
calibration by signal injection. The combination grid has 69 cells: 15 text
models on 10-K/10-Q filings and 8 on 8-K filings, each at three horizons.

## Main results

Every number below is read from a table in `results/tables/`.

- No challenger beats HAR-RV standalone: 0 of 180 comparisons under squared
  error (`dm_pairwise_clustered.md`).
- Against the recalibrated HAR reference, 38 of 69 combination cells show a
  genuine gain (`m1_ensemble_primary.md`). Against the firm-identity
  reference 8 cells survive and against the five-model price pool 9
  (`firm_identity_ensemble.md`, `maximal_reference_ensemble.md`). In the
  primary specification no cell passes all three references and the two
  survivor sets are disjoint (`control_intersection_ensemble.md`). In a post
  hoc specification analysis, other firm-mean definitions or an equal-weight
  pool leave at most 9 of 69. With a validation-selected single price model as
  the price reference, 6 cells pass all three, and up to 14 with other firm
  means on a single seed (`day_weighted_cis_and_spec_sensitivity.md`). A
  zero-text firm-mean term beats the recalibrated HAR in 4 of 6
  channel-by-horizon comparisons on the day-clustered test, 3 after Holm
  correction over the six (`day_weighted_cis_and_spec_sensitivity.md`; column
  `firm_beats_fR` of `firm_identity_ensemble.csv`).
- Masking firm identifiers removes a pooled median of 0.51 of the 8-K gain
  over HAR (filing-weighted), taken over six cells (prompted Qwen3-32B and
  fine-tuned FinBERT at three horizons; `anon_arm.md`, `anon_share_ci.md`). This
  is a masking share, specific to that intervention, and not a causal identity
  share.
- What survives is a small 8-K residual from the prompted Qwen3-32B model:
  +0.2–0.4% over the firm-identity reference on a day-weighted basis (+0.2–0.5%
  filing-weighted; `day_weighted_effects.md`). The price pool absorbs it, and
  the prompted model has no detectable economic value: its Sharpe-ratio change
  in inverse-variance portfolios is significant in none of its six cells
  (`portfolio_econ.md`). VaR backtests and a utility fee, run for six other text
  models, show no robust value either (`var_backtest.md`, `utility_value.md`).
- The null does not show that text has no value. Requiring a cell to pass all
  three references has limited power: in a post hoc design, a learnable
  filing-weighted 1% signal is caught in 20 of 24 8-K cells, but in at most 6 of
  45 10-K/10-Q cells for signals up to 3% (`signal_injection_power_learnable.md`).
  The firm-identity reference also absorbs legitimate firm-stable content.
- A post hoc two-sided purge of the validation-boundary rows keeps the number of
  cells that pass all three references at 0 of 69 (`boundary_purge_both.md`).
  Early stopping of the trained text models was not redone for this check.

## Models

| Block | Arms |
|---|---|
| A. Price only | A1 historical volatility, A2 HAR-RV, A3 GARCH, A4 EGARCH, A5 ARIMA, A6 SHAR and HARQ, A7 HAR-X with log VIX |
| B. Classical text | B1 bag-of-words ridge, B2 TF-IDF ridge, B3 Loughran–McDonald linear, B4 Loughran–McDonald features |
| C. Neural text | C1 BERT, C2 FinBERT (long-document strategies S1 truncation, S2 chunk mean, S3 chunk attention, S4 hierarchical), C3 RoBERTa, C4 Longformer (S5, 4,096 tokens), C5 frozen LLM embeddings (Qwen3, gte-Qwen2, e5-mistral) with a regression head, C6 a numeric forecast elicited from a prompted Qwen3-32B |
| D. Fusion | D1 concatenation MLP, D2 gated fusion, D3 LLM-embedding gated fusion, D4 C6 with price lags in the prompt |

One config per trained arm is in `configs/models/`; A6, A7, C6 and D4 are run by
scripts (`scripts/experiments/stronger_baselines.py`,
`scripts/analysis/vix_control.py`, `scripts/experiments/e1_llm_forecast/`).
Cross-family probes (Llama-3.1-70B, Gemma-3-27B, Mistral-Small-24B, Phi-4,
Yi-1.5-34B) reuse the C6 prompt.

## Repository contents

| Path | Contents |
|---|---|
| `docs/SP500Vol-Bench_technical_supplement.pdf` | The technical supplement to the paper (sections S1–S19, cited in the paper as Supp. S1–S19) |
| `release/accession_index.csv` | The benchmark index: accession number, CIK, ticker, form, filing time, effective trading day and split for each filing |
| `release/split_definition.md` | The split rule and filing counts per split |
| `release/DATA_CARD.md` | Datasheet for the released data |
| `release/raw_generations/` | 556,992 prompted-LLM generations in 1,221 parquet shards, with the parsed forecasts |
| `release/config_hashes.csv`, `release/run_configs/` | The 240 production run configurations and their SHA-256 fingerprints |
| `release/tag_manifest.txt` | The git tags that fixed each dated specification |
| `results/tables/` | The evidence tables (aggregate statistics) |
| `results/HPO_ARM_SPEC.md` | The design of the tuned-challenger arm, fixed in a dated record before evaluation (its fields are in `configs/hpo_arm.yaml`). Only the two FinBERT searches reached the test evaluation, and Track B and the validation recheck of the other input strategies were not run (`configs/pretest_evaluation_protocol.md`, section 4). Its log-space seed average applies to the tuned arm only, while the main grid averages seeds arithmetically |
| `configs/` | Data, model and ablation configs, and the dated specification records (`prereg_*.md`, `pretest_evaluation_protocol.md`, `hpo_arm.yaml`) |
| `src/sp500vol/` | The library: EDGAR fetching and parsing, point-in-time alignment, features, models, training and evaluation |
| `scripts/` | Command-line entry points (`build_dataset.py`, `train.py`, `run_matrix.py`, ...), the analyses (`scripts/analysis/`) and the experiment runners (`scripts/experiments/`) |
| `tests/` | The test suite (33 modules) |
| `data/` | Directory skeleton for the data the pipeline builds; no data is committed |

## What is not included

**CRSP data.** Prices and returns come from CRSP, accessed through the
University of Leeds subscription to Wharton Research Data Services (WRDS). The
licence allows research use but not redistribution of the data or of per-row
quantities derived from it. The repository therefore contains no daily returns,
realised-volatility labels, price features or per-row predictions of the trained
and price models (each predictions file carries its label). The only per-row
forecasts released are the parsed outputs of the prompted models in
`release/raw_generations/`, whose prompts contain no price data. The repository
also omits the two CRSP-derived crosswalks: the S&P 500 membership intervals and
the point-in-time PERMNO–CIK link windows. Anyone with WRDS access can rebuild
these with the released scripts. One CRSP-derived input of the SEC analyses
cannot be rebuilt from them: the per-filing return-match file
`results/tables/_realized_returns.parquet`. The CRSP extracts of the MAEC panel
are described under "External panels". The SHAR baseline (A6) has forecasts
only for the filings whose return match this file flags as reliable, and the
firm-identity and price-pool references are fitted on the rows where all five
price models, A6 included, have forecasts. Recomputing these two references,
the all-three count or any analysis on the same rows therefore needs the file,
and the economic-value analyses read its forward returns. Many other analyses
do not need it. Examples are the recalibrated-HAR grid, the standalone
comparisons, the pooled test, the masking share, the item-code control and the
prompted-model probes. The paper-to-script map below marks the analyses that
need the file. The step that built the file is not part of the released code
(see `REPRODUCIBILITY.md`).

**D4 generations.** The D4 arm gave the prompted model three CRSP-derived
realised-volatility lags inside the prompt, and some of its outputs repeat those
values verbatim. Its 51,229 generations are therefore not released. The D4
results in the evidence tables are aggregate statistics and remain. Other
prompted-model generations that are not in this release, among them the masking
arm and the prompt-adaptation pilot, are listed in
`release/raw_generations/README.md`.

**Filing texts and model weights.** The filing texts are public but are not
redistributed; `release/accession_index.csv` is the exact list to fetch from
EDGAR. Fine-tuned checkpoints are not published.

**External panels.** The MAEC earnings-call panel (whose labels also come from
CRSP) and the Yelp review panel are not redistributed. The scripts that build
them expect the original downloads. The MAEC and Yelp scripts read their inputs
from `$SP500VOL_MAEC_ROOT` and `$SP500VOL_YELP_ROOT`, or from
`data/second-domain/earnings_calls/` and `data/second-domain/yelp/` when these
are unset. The prompted-model outputs on MAEC and on Yelp (the prompted
Llama-70B forecasts and their zero-content probe) are not released either. The
MAEC panel builder
(`scripts/experiments/second_domain/maec_build_panel.py`) also reads a call
manifest, three CRSP extracts (S&P 1500 daily returns for 2014–2019, a
ticker-to-PERMNO map and a gap-fill for S&P 500 firms), a price-coverage file
and the CRSP names file. The steps that produced the manifest, the three
extracts and the coverage file are not part of the released code.

**VIX series.** The A7 baseline (HAR-X with log VIX) and the VIX-augmented
reference use the CBOE Volatility Index from FRED (series VIXCLS), which is not
redistributed. `scripts/analysis/vix_control.py` reads it from
`results/tables/_vix_daily_raw.csv`. If that file is missing, the script stops
and prints the download command:
`curl -sL 'https://fred.stlouisfed.org/graph/fredgraph.csv?id=VIXCLS' -o results/tables/_vix_daily_raw.csv`.
With the file in place, the script keeps the daily closes from 2009-12-01 to
2025-12-31, writes them to
`results/tables/_vix_daily.csv` and checks the row count and two known values
(the March 2020 peak and the 2017 low). Each filing uses the last close strictly
before its effective trading day.

## Setup

Requires Python 3.11 and [uv](https://github.com/astral-sh/uv).

```bash
git clone https://github.com/Beiciccc/SP500Vol-Bench.git
cd SP500Vol-Bench
uv sync --extra dev --extra viz
cp .env.example .env    # set EDGAR_USER_AGENT="Your Name your.email@example.com"
uv run pytest tests/ -m "not slow and not gpu and not network"
```

SEC EDGAR requires a contact in the user agent, so set `EDGAR_USER_AGENT` before
fetching filings. The full corpus needs roughly 50–100 GB of disk; set
`SP500VOL_DATA_ROOT` to keep it outside the repository. `build_dataset.py`,
`ingest_wrds.py` and `train.py` read `.env` themselves; for the other scripts,
export the variables in the shell (for example `set -a; . ./.env; set +a`).
The B3 and B4 arms need the Loughran–McDonald master dictionary, downloaded
separately to `data/external/loughran_mcdonald.csv`.

## Reproducing the results

### Without a CRSP licence

```bash
uv run python scripts/analysis/config_fingerprints.py --verify-preimages
uv run pytest tests/ -m "not slow and not gpu and not network"
```

The first command re-hashes the 240 released run configurations against
`release/config_hashes.csv`. The evidence tables in `results/tables/` are the
outputs of the analysis scripts, and the paper's results are read from them.
The exceptions are the panel-construction counts (914 membership spells, 411 of
them missing from a present-day constituent list, 31 corrected links for 23
firms), panels (a) and (b) of Figure S1 and block (b) of Table S1. These come
from the CRSP-derived membership and link files, which `scripts/ingest_wrds.py`
rebuilds. The generations in `release/raw_generations/` show the raw model
output behind each parsed forecast. The inference code stores the first 2,000
characters of each output. This cuts only the reasoning-mode outputs in
`raw_elic_think/`, where the answer can be checked from the string in 70 of the
3,992 rows. `REPRODUCIBILITY.md` gives more detail.

### With a CRSP licence

1. Export from WRDS the CRSP S&P 500 constituents file with daily prices and
   returns (`sp500_constituents_2010_2025_csv.zip`) and the CRSP/Compustat Merged
   link table (`ccm_csv.zip`), then build the membership table, the PERMNO–CIK
   links and the daily return store:
   `uv run python scripts/ingest_wrds.py --wrds-dir <export directory>`.
   The entity-masking arm also reads the CRSP names and Compustat company files
   (see `scripts/analysis/anon_mask_build.py`). It needs spaCy 3.8 and the
   en_core_web_lg 3.8.0 model, which the locked environment does not include:
   `uv pip install "spacy>=3.8,<3.9" https://github.com/explosion/spacy-models/releases/download/en_core_web_lg-3.8.0/en_core_web_lg-3.8.0-py3-none-any.whl`
   (a later `uv sync` removes both again).
2. Fetch, parse and align the filings: `make data`, which runs
   `scripts/build_dataset.py --config configs/data/full.yaml`.
3. Train the arms with
   `uv run python scripts/train.py --model <id> --disclosure <long_form|event_driven|combined> --seed <2026|2027|2028>`,
   or the GPU matrix with `scripts/run_matrix.py`. The prompted-LLM arms run
   through `scripts/experiments/e1_llm_forecast/` (`run_inference.py`, then
   `postprocess.py`; see `README_BOX.md` there). The paper's C6 and D4 runs used
   full-precision Qwen3-32B in bf16 with tensor parallelism over two GPUs
   (`--model Qwen/Qwen3-32B --tp 2`); `run_inference.py` defaults to the int4
   AWQ checkpoint on one GPU, which is a different model.
4. Run the analyses below from the repository root. They read the per-run
   predictions in `results/runs/` and write to `results/tables/`. The three
   references and the all-three count are computed in this order:
   `forecast_combination.py` and `dm_pairwise.py`, then `m1_clustered.py`,
   `m1_ensemble_primary.py`, `withindate_placebo.py`,
   `scripts/experiments/stronger_baselines.py` (the A6 SHAR runs in the price
   pool), `maximal_reference_firm_control.py`, `control_intersection.py` and
   `basis_alignment_ensemble.py`. Most later analyses read the ensemble tables
   these produce. `stronger_baselines.py`, `maximal_reference_firm_control.py`
   and `basis_alignment_ensemble.py` need `results/tables/_realized_returns.parquet`
   (see "What is not included"). Many scripts
   compare what they recompute with the committed tables and stop if the two
   disagree. Some scripts refuse to overwrite their committed output. In
   `scripts/analysis/` these are `anon_score.py`, `anon_share_bootstrap.py`,
   `rangebased_cascade.py`, `public_variant_cascade.py`,
   `crossfamily_gemma27.py`, `crossfamily_llama70_probe.py`,
   `elicitation_fairness.py`, `hpo_test_eval.py` and
   `mechanism_identity_predictability.py`. In
   `scripts/experiments/second_domain/` they are `maec_protocol.py` and
   `maec_published_scorer.py`. To rerun one of them, move its output aside.
   `mechanism_identity_predictability.py`
   and the two MAEC scripts accept `--force-rerun` with `--reason` instead, and
   `hpo_test_eval.py` has its own override flag, which adds a rerun notice to
   its output. Run the two cascade scripts with `--mode g1` before
   `--mode final`.

### Paper-to-script map

Scripts are in `scripts/analysis/` unless a path is given. Outputs are in
`results/tables/`.

| Paper result | Script | Output |
|---|---|---|
| Standalone comparisons with HAR-RV (0 of 180) | `dm_pairwise.py`, then `m1_clustered.py` | `dm_pairwise.{csv,md}`, `dm_pairwise_clustered.{csv,md}`, `m1_clustered.{csv,md}` |
| Model confidence sets and tests of superior predictive ability (needs `_realized_returns.parquet` and the A7 runs, which `vix_control.py` writes from the VIX series) | `row13_spa_mcs.py` | `row13_spa_mcs.{csv,md}`, `row13_spa_mcs_panels.csv` |
| Gain over recalibrated HAR (38 of 69) | `forecast_combination.py`, then `m1_ensemble_primary.py` | `forecast_combination_grid.csv`, `m1_ensemble_primary.{csv,md}` |
| Pooled test over all 69 cells (t = 8.3) | `omnibus_m1.py` | `omnibus_m1.{csv,md}` |
| Firm-identity and price-pool references, the all-three count and the zero-text firm mean (8, 9, 0; needs `_realized_returns.parquet`) | `maximal_reference_firm_control.py` and `control_intersection.py` (single seed), then `basis_alignment_ensemble.py` (seed ensemble) | `firm_identity_control.{csv,md}`, `maximal_reference.{csv,md}`, `control_intersection.{csv,md}`; `firm_identity_ensemble.{csv,md}`, `maximal_reference_ensemble.{csv,md}`, `control_intersection_ensemble.{csv,md}` |
| Four firm-mean definitions (needs `_realized_returns.parquet`) | `firm_fe_battery.py` | `firm_fe_battery.{csv,md}` |
| FinBERT tuning and the within-firm constructions | `hpo_test_eval.py` (test evaluation of the ASHA-tuned FinBERT; the search is `scripts/experiments/hpo/asha_hpo.py`), `row3_tuned_m1.py` (scoring of the learning-rate sweep trained by `scripts/experiments/row3_tuned/tune_challengers.py`), `row2_delta_demeaned_m1.py` (within-firm constructions; needs `_realized_returns.parquet`) | `hpo_test_eval.{csv,md}`, `row3_tuned_m1.{csv,md}`, `row2_delta_demeaned_m1.{csv,md}` |
| Day-weighted effect sizes and the 8-K residual (needs `_realized_returns.parquet`) | `day_weighted_effects.py` | `day_weighted_effects.{csv,md}`, `day_weighted_c6_levels.csv` |
| Validation-boundary purge (needs `_realized_returns.parquet`) | `boundary_purge_ladder.py` (val/test edge), `boundary_purge_both.py` (both edges) | `boundary_purge_ladder.{csv,md}`, `boundary_purge_both.{csv,md}` |
| Day-weighted intervals, zero-text comparisons, reference-specification sensitivity | `day_weighted_cis_and_spec_sensitivity.py` | `day_weighted_cis_and_spec_sensitivity.{csv,md}` |
| Power calibration (needs `_realized_returns.parquet`) | `signal_injection_power.py` (signal in test only), `signal_injection_power_extended.py` (levels up to 5%), `signal_injection_power_learnable.py` (signal in validation and test) | `signal_injection_power.{csv,md}`, `signal_injection_power_extended.{csv,md}`, `signal_injection_power_learnable.{csv,md}` |
| Variance-unit QLIKE (the cascade needs `_realized_returns.parquet`) | `variance_unit_cascade.py`, `power_units_diagnostics.py` (`m1_ensemble_primary.py` writes the variance-unit grid) | `variance_unit_cascade.{csv,md}`, `variance_unit_standalone180.csv`, `power_units_diagnostics.md`, `m1_variance_unit.{csv,md}` |
| Two-way clustering (needs `_realized_returns.parquet`) | `twoway_cluster.py`, `residual_symmetric_holm.py` | `twoway_cluster.{csv,md}`, `residual_symmetric_holm.{csv,md}` |
| Range-based labels (Parkinson, Garman–Klass; the cascade needs `_realized_returns.parquet`) | `rangebased_labels.py`, then `rangebased_cascade.py` | `rangebased_cascade.{csv,md}` |
| Public-price labels (the cascade needs `_realized_returns.parquet`) | `label_parity.py`, `public_variant_labels.py`, then `public_variant_cascade.py` | `label_parity.{csv,md}`, `public_variant_cascade.{csv,md}`, `public_variant_leaderboard.csv` |
| Masking share (`anon_mask_build.py` needs spaCy 3.8 and en_core_web_lg 3.8.0, see step 1 above) | `anon_mask_build.py`, `anon_run_arms.py`, `anon_run_arms_lf.py`, `anon_score.py`, `anon_share_bootstrap.py`; matched-firm swap: `matched_firm_swap.py` | `anon_arm.{csv,md}`, `anon_arm_lf.{csv,md}`, `anon_share_ci.{csv,md}`, `matched_firm_swap.{csv,md}`. The 100-document samples for the manual check of the masking rules (`results/anon/mask_audit_sample.md` and `mask_audit_sample_lf.md`, written by `anon_mask_build.py`) hold original and masked filing excerpts and are not included. The leak rates in `anon_arm.md` and `anon_arm_lf.md` are computed over all masked documents |
| Item-code control | `itemcode_control.py` | `itemcode_control.{csv,md}` |
| Prompting versus embeddings on identical excerpts | `c5x_input_parity.py` | `c5x_input_parity.{csv,md}` |
| Contamination probes (date only, date and ticker) | `llm_contamination.py` | `llm_contamination.{csv,md}` |
| Llama-3.1-70B date-and-ticker probe | `crossfamily_llama70_probe.py` | `crossfamily_llama70_probe.{csv,md}` |
| Gains before and after the training cutoff (0 of 12) | `postcutoff_effects.py` | `postcutoff_effects.{csv,md}` |
| Paraphrased prompts, repeat decodes and reasoning mode | `elicitation_sensitivity.py` | `elicitation_sensitivity.{csv,md}` |
| Other model families and the health screen | `crossfamily_llm.py`, `crossfamily_llama70.py`, `crossfamily_llama70_ens.py`, `crossfamily_mistral24.py`, `crossfamily_gemma27.py`, `crossfamily_standalone.py` | `crossfamily_llm.{csv,md}`, `crossfamily_llama70.{csv,md}`, `crossfamily_llama70_ens.{csv,md}`, `crossfamily_mistral24.{csv,md}`, `crossfamily_gemma27.{csv,md}`, `crossfamily_standalone.{csv,md}` |
| Prompt-adaptation pilot | `elicitation_fairness.py` | `elicitation_fairness_pilot.json` |
| HAR with log VIX (A7) and the VIX-augmented reference | `vix_control.py` (needs the VIX series, see "What is not included") | `vix_control.{csv,md}`, `vix_control_harx.csv` |
| Design of Kogan et al. (2009) on this panel (needs `_realized_returns.parquet`) | `kogan_dissolve.py` | `kogan_dissolve.{csv,md}` |
| Economic value (needs `_realized_returns.parquet`) | `portfolio_econ.py`, `utility_value.py`, `var_backtest.py` | `portfolio_econ.{csv,md}`, `utility_value.{csv,md}`, `var_backtest.{csv,md}` |
| Deployable (expanding-window) weights | `deployable_combiner.py` | `deployable_combiner.{csv,md}`, `deployable_combiner_quarters.csv` |
| Encompassing regressions (in-sample on the test split) | `encompassing.py` | `encompassing_regression.md` |
| Portability: MAEC earnings calls | `scripts/experiments/second_domain/maec_*.py`, then `maec_audit_table.py` | `maec_audit.{csv,md}` |
| Portability: Yelp reviews | `scripts/experiments/second_domain/yelp_*.py` (`yelp_cascade_table.py` assembles the cascade) | `yelp_cascade.{csv,md}`; the multi-arm summary `yelp_multiarm.{csv,md}` was compiled by hand from the per-arm Yelp runs, and no script regenerates it |
| Predicting the sign of the identity effect (ρ = 0.59; needs `_realized_returns.parquet` and the MAEC and Yelp outputs) | `mechanism_identity_predictability.py` | `mechanism_identity.{csv,md}` |

The marked rows need the file in one of two ways. Most depend on the A6
forecasts, which exist only for the filings that the file flags as reliable
(see "What is not included"). The economic-value scripts read its forward
returns and its `ret_match_ok` flag directly.
Scripts that only combine committed tables, such as `control_intersection.py`,
`day_weighted_cis_and_spec_sensitivity.py` and `power_units_diagnostics.py`,
run without it.

`results/tables/holm_families.md` lists the main multiple-testing families and the
table that carries each.

The figures of the technical supplement are drawn from the evidence tables by
`scripts/analysis/supp_figs/F<n>_*.py` (Figure S<n>), except panels (a) and (b)
of Figure S1, which read the CRSP membership table that `scripts/ingest_wrds.py`
rebuilds. `F1_membership_panel.py` stops when that table is missing, so panel
(c) can be redrawn only together with panels (a) and (b). Block (b) of Table S1
uses the same CRSP-derived tables and has no
script here. Several other tables of the technical supplement are assembled by
the `T<n>_*.py` scripts there (Table S<n>). The standalone model comparisons on one
training seed come from `scripts/compare_runs.py` and `scripts/dm_vs_baseline.py`
(`compare_full_*`, `dm_full_*`), and the exit-stratified and
weak-versus-strong-baseline tests from `e3_l2.py`.

### Licence-free variant

The labels and price features can also be rebuilt from public daily adjusted
closes (Yahoo Finance) on the benchmark's own label windows
(`label_parity.py`, `public_variant_labels.py`). Public data cover 72.6% of the
training rows, 89.3% of the validation rows and 95.2% of the test rows. Coverage
is lowest for firms that later left the index (31.5% of their rows, against
97.3% for the others). `public_variant_cascade.py` reruns the standalone
comparisons and all three references on the covered rows: no text or fusion model
beats HAR-RV standalone in variance-unit QLIKE, and 1 of 69 cells passes all
three references
(`results/tables/public_variant_cascade.md`). The public prices are not
redistributed either; the scripts fetch them. The variant was built alongside
the CRSP panel: the scripts screen tickers and verify label windows against
CRSP, and the references reuse the frozen text-model forecasts and the GARCH,
EGARCH and ARIMA forecasts, which were fitted on CRSP returns. A run without
CRSP access therefore needs those checks removed, those price models refitted on
public returns and the text models retrained on the public labels.

## Names in files

Scripts, evidence tables and column names keep the working names used during
the analysis. The paper and the technical supplement use these terms instead.

| In files | In the paper |
|---|---|
| ladder, rung, cascade | the three references, applied in turn (they are not nested); in the Kogan-style and MAEC files, the successive steps of those analyses (L0 to L5 in the Kogan-style files) |
| ladder in verdict wording (decision, verdict, language, B0 or pre-registered ladder, and ladder tier) | the graded verdict wording that a dated record fixes, not the three references |
| conjunction, intersection | passing all three references (the all-three count) |
| maximal pool, maximal reference, `Rstar` | the five-model price pool |
| firm identity, firmID, `Rfirm` | the firm-identity reference |
| bound, bracket, reference interval, interval bound, triangulation, shortcut share, bounded residual | no counterpart: the references are not nested and give no bounds. The "reference-interval bound" (median 0.72) is the share of the gain over HAR that the firm-identity reference absorbs, which the technical supplement (S4) treats as specific to that intervention |
| M1 increment | the gain over recalibrated HAR |
| anon, anonymisation | masking of firm identifiers |
| identity share | in the masking and swap files, the masking share (or, where stated, the swap retention), each specific to its intervention; in the MAEC and Yelp files, the error that the ticker or business mean removes relative to the error the text removes (technical supplement, S8 and S18) |
| healthy, instrument-dead | passes or fails the health screen |
| prereg, registered, pre-registered | a dated specification record |
| reprice | re-evaluation under the audit's references |
| LF, ED | 10-K/10-Q (long-form) and 8-K (event-driven) filings |
| C6 | prompted Qwen3-32B (the other model codes are listed under Models) |

Where a table calls a test family pre-declared, its script fixed the family
before computing it. Only the analyses listed below have a dated record.

## Dated specifications

The protocol as a whole was not pre-registered. Holm correction, the
label-shuffle placebo and recalibrated HAR were specified first. An internal
review then added day clustering, the firm-identity reference and the price
pool, and replaced single-seed text forecasts by three-seed averages, which
raised the count against recalibrated HAR from 29 to 38 cells. The three
references and the rule that a cell must pass all three were set before the
dated records existed and are not covered by them. Several later
audit families were specified in dated records under `configs/` before their
statistics were computed: the ASHA tuning of FinBERT (`hpo_arm.yaml`, with the
design in `results/HPO_ARM_SPEC.md`, and `pretest_evaluation_protocol.md`), the
Llama-3.1-70B three-run average, the Mistral-Small-24B and Gemma-3-27B probes,
the Llama-3.1-70B date-and-ticker probe, the omnibus test and item-code
(earnings-window) control for the 8-K residual, the masking and long-form swap
arms, the mechanism test, the
range-based and public-price labels, MAEC and elicitation fairness
(`prereg_*.md`). The earlier learning-rate sweep was scored on test
before the tuning record existed, and the Yi-1.5-34B, Phi-4 and single-run
Llama-3.1-70B probes predate the records. The 12-test symmetric family for the
residual, the 8-K matched-firm swap and the Yelp audit have no dated record. The
analyses were developed in a private working repository, where a git tag pinned
each record. `release/tag_manifest.txt` lists those tags.

The day weighting of effect sizes, the validation-boundary purge, the learnable
power design, the extension of the power calibration to gains of 2–5%, the unit
diagnostics and the alternative-specification counts, including the Holm
correction of the zero-text comparisons, are post hoc (technical supplement,
S19). The per-cell power calibration has no dated record either. Only the
injection grid of the pooled test over all 69 cells is fixed in one (section D
of `configs/prereg_residual_family_audit.md`).

The records in `configs/` are English translations of the records as last
revised. A section added after a record's last tag carries its own date and
states that it was written after the statistics. In these public copies, labels
and attributions from the internal review were replaced with neutral wording
("internal adversarial dry-run"), and the motivations taken from that dry-run
are paraphrased rather than quoted. No specified field, threshold, branch or
number was changed. The records also refer to the draft of the paper current at
their date, for example to its table and section numbers, its abstract wording
and sentences planned for it. Where the published reading differs, the paper and
the technical supplement govern. Examples are the reading of the
elicitation-fairness pilot (S2 and S3), the disclosure of the learning-rate
sweep, which Table S5(a) paraphrases, and the Yelp entity-disjoint split
mentioned in the MAEC record, which has no dated specification.

Three copies also carry bracketed release notes, marked as such
(`configs/prereg_maec_audit.md`, `configs/prereg_elicitation_fairness.md` and
`results/HPO_ARM_SPEC.md`). The notes say what was run, what is not included or
which tag pins a revision. They leave the specified fields as recorded. Some
evidence tables quote or restate a record's branches: `anon_arm.md`,
`anon_arm_lf.md`, `crossfamily_gemma27.md`,
`crossfamily_mistral24.md`, `hpo_test_eval.md`, `maec_audit.md`,
`mechanism_identity.md`, `omnibus_m1.md` and `swap_longform_retirement.md`.
They keep the record's references to the paper's title, wording and planned
sentences. Where the published reading differs, the paper and the technical
supplement govern here too. Their quotations were translated separately from
the records in `configs/` and can differ in wording. The thresholds and
branches are the same.

## Tests and continuous integration

`.github/workflows/ci.yml` runs the fast tests on Python 3.11 and lints the
library and the tests with ruff. The analysis scripts are checked only for
errors such as undefined names, and mypy runs in advisory mode.

## Intended use

The benchmark and models are research artefacts and are not financial advice.
The study uses public SEC filings, licensed market data and public research
datasets, and involves no human subjects.

## Citation

```bibtex
@inproceedings{zhang2027sp500volbench,
  title     = {{SP500Vol-Bench}: A Point-in-Time Benchmark and Identity-Controlled Audit of Disclosure-Based Volatility Forecasting},
  author    = {Zhang, Kun and Xia, Chunwei},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027},
  note      = {AAAI-27, to appear}
}
```

## Licence

The code is released under the MIT licence (`LICENSE`), as are the data files
in `release/`, the evidence tables in `results/tables/` and the technical
supplement in `docs/`. The generations in `release/raw_generations/` are outputs
of third-party models, and their use may also be subject to those models'
licences. No CRSP data are included. Data rebuilt from CRSP fall under the
user's own CRSP/WRDS licence, and the attribution those terms require is given
in `release/DATA_CARD.md`. The VIX series that the A7 arm uses is Chicago Board
Options Exchange, CBOE Volatility Index: VIX [VIXCLS], retrieved from FRED,
Federal Reserve Bank of St. Louis. It is not redistributed here (see "What is
not included").

## Contact

Kun Zhang (pjdf0740@leeds.ac.uk) and Chunwei Xia (C.Xia@leeds.ac.uk), School of
Computer Science, University of Leeds.
