# Data card: SP500Vol-Bench (public release)

A datasheet (in the style of Gebru et al.) for the redistributable part of
SP500Vol-Bench. The benchmark links SEC filings of point-in-time S&P 500
constituents to the volatility realised after each filing, without look-ahead
and without survivorship bias.

## Motivation

SP500Vol-Bench was built to test whether the text of regulatory filings adds
out-of-sample information about future volatility beyond price-based forecasts
such as HAR-RV, and how much of any gain reflects the identity of the filer
rather than the content of the filing. It accompanies the AAAI-27 paper
"SP500Vol-Bench: A Point-in-Time Benchmark and Identity-Controlled Audit of
Disclosure-Based Volatility Forecasting" by Kun Zhang and Chunwei Xia (School of
Computer Science, University of Leeds).

## Composition of this release

- **`accession_index.csv`**: 144,129 filings (7,892 10-K, 23,709 10-Q and
  112,528 8-K) from 803 registrants, 2010–2025. Columns: `accession`, `cik`,
  `ticker`, `form`, `filing_time_utc`, `effective_trading_day`, `split`. The
  filing text is not included; it can be fetched from SEC EDGAR by accession
  number, and the index is the exact pull list.
- **`split_definition.md`**: the chronological split rule and counts (92,756
  training, 18,229 validation and 33,144 test filings).
- **`config_hashes.csv`** and **`run_configs/`**: SHA-256 fingerprints of the
  240 production run configurations and the configuration files they hash.
- **`raw_generations/`**: 556,992 prompted-LLM generations on validation and test
  filings, with the parsed forecasts. The prompts contain filing metadata (form
  type, 8-K item codes and filing date) and the filing text, and no price data.
  The contamination probe replaces the filing text with the ticker.

## What is not included, and why

- **CRSP-derived data.** Realised-volatility labels, daily returns, price
  features and the per-row predictions of the trained and price models (each
  predictions file carries its label) are derived from CRSP data obtained
  through WRDS, whose licence does not allow redistribution. The only per-row
  forecasts released are the parsed outputs of the prompted models in
  `raw_generations/`, whose prompts contain no price data. The same restriction
  applies to the 914 S&P 500 membership intervals and the 30,100 point-in-time
  PERMNO–CIK link windows, which contain CRSP identifiers and dates. Everything
  needed to regenerate them with a CRSP subscription is provided: the filing
  index, the split rule and the code (`scripts/ingest_wrds.py`,
  `scripts/build_dataset.py`). The one exception is the per-filing return-match
  file (`results/tables/_realized_returns.parquet`), and the step that built it
  is not part of the released code. The SHAR baseline has forecasts only for
  the filings whose return match the file flags as reliable, and the
  firm-identity and price-pool references are fitted on the rows where all five
  price models have forecasts. Recomputing these references, the all-three
  count or any analysis on the same rows therefore needs the file, and the
  economic-value analyses read its forward returns. Many other analyses do not
  need it. Examples are the recalibrated-HAR grid, the standalone comparisons,
  the pooled test, the masking share, the item-code control and the
  prompted-model probes. The paper-to-script map in `../README.md` marks the
  analyses that need the file.
- **D4 generations.** The D4 arm's prompts contained the filer's recent realised
  volatility computed from CRSP returns, and some outputs repeat those values.
  Its 51,229 generations are therefore withheld; see
  `raw_generations/EXCLUDED_ROWS.md`.
- **Other generations.** Other prompted-model generations that are not in this
  release, among them the masking arm and the prompt-adaptation pilot, are
  listed in `raw_generations/README.md`.
- **VIX series.** The A7 baseline and the VIX-augmented reference use the CBOE
  Volatility Index from FRED (series VIXCLS), which is not redistributed.
  `scripts/analysis/vix_control.py` reads it from
  `results/tables/_vix_daily_raw.csv`. If that file is missing, the script stops
  and prints the FRED download command. Otherwise it writes the closes from
  2009-12-01 to 2025-12-31 to `results/tables/_vix_daily.csv`.
- **Model checkpoints.** Not published because of their size. The three horizon
  checkpoints of the long-form FinBERT model with truncated input (C2, strategy
  S1) no longer exist (technical supplement, Table S14).

## Collection and preprocessing

- Universe and returns: CRSP via WRDS (survivorship-free S&P 500 constituents,
  CIZ format), accessed through a University of Leeds subscription.
- Disclosure text: SEC EDGAR, fetched within the SEC's fair-access rate limits.
- PERMNO to CIK: point-in-time link windows from the CRSP/Compustat Merged
  database, plus 23 audited manual overrides (31 link windows) for mergers and
  registrant successions. `scripts/ingest_wrds.py` keys each override by ticker
  and a date inside its index membership, with the CIKs and succession dates;
  the PERMNO is looked up in the user's own WRDS export, so no CRSP identifier
  is stored in the code.
- Labels: forward realised volatility over 5, 10 and 20 trading days from CRSP
  daily total returns, aligned to each filing's effective trading day with no
  look-ahead.

## Recommended uses

Benchmarking disclosure-text against price-only volatility models under strong
baselines; studying survivorship and selection effects in financial NLP;
research on evaluation protocols. The data and models are research artefacts and
not investment advice.

## Distribution and licence

The files in this directory are released under the MIT licence, like the code.
They are derived from public SEC EDGAR records, the project's own run
configurations and the outputs of the prompted models. Which filings the index
covers, and their tickers, follow the point-in-time S&P 500 membership in the
CRSP constituents file, but the index holds only public identifiers (accession
number, CIK, ticker, form and dates) and the split. The generations are outputs
of third-party models (Qwen3, Llama 3.1, Gemma 3, Mistral Small, Phi-4, Yi-1.5),
and their use may also be subject to those models' licences.

## Attribution

The CRSP and WRDS terms require the first two notices.

- Volatility labels: "Calculated (or Derived) based on data from CRSP © 2026
  Center for Research in Security Prices, LLC."
- "Wharton Research Data Services (WRDS) was used in preparing this work. This
  service and the data available thereon constitute valuable intellectual
  property and trade secrets of WRDS and/or its third-party suppliers."
- VIX (used by the A7 baseline and the VIX control, not redistributed): Chicago
  Board Options Exchange, CBOE Volatility Index: VIX [VIXCLS], retrieved from
  FRED, Federal Reserve Bank of St. Louis.

## Maintenance

Maintained by the authors (Kun Zhang, pjdf0740@leeds.ac.uk; Chunwei Xia,
C.Xia@leeds.ac.uk). Regeneration is scripted; see `../README.md`. Versions are
identified by git commit.
