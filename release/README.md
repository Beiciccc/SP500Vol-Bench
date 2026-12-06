# SP500Vol-Bench: released data

This directory holds the parts of SP500Vol-Bench that can be redistributed: the
filing index, the split rule, the run fingerprints and the prompted-LLM
generations. It contains no licensed market data. Rebuilding the labels, price
features and model predictions needs a CRSP subscription through WRDS, which
also supplies the index membership and the PERMNO–CIK links.

## Contents

| File | What |
|---|---|
| `accession_index.csv` | 144,129 filings: accession number, CIK, ticker, form (10-K, 10-Q, 8-K), filing time (UTC), effective trading day and split |
| `split_definition.md` | The chronological split rule and filing counts |
| `config_hashes.csv` | SHA-256 fingerprints of the 240 production run configurations: the original digest, the digest of the released file and the fields changed before release |
| `run_configs/` | The 240 resolved `config.json` files; re-hash them with `scripts/analysis/config_fingerprints.py --verify-preimages` |
| `raw_generations/` | 556,992 prompted-LLM generations in 1,221 parquet shards, with the parsed forecasts. The prompts hold filing metadata and filing text (for one probe, the metadata and the ticker instead of the text) and no price data |
| `tag_manifest.txt` | The git tags that fixed each dated specification record |
| `DATA_CARD.md` | Datasheet |

The evidence tables the paper reads its numbers from are in `../results/tables/`.

## Regenerating the full dataset (CRSP subscription required)

```
scripts/ingest_wrds.py      # WRDS export -> membership, PERMNO-CIK links, daily returns
scripts/build_dataset.py    # EDGAR fetch + parse + point-in-time alignment -> aligned filings with labels
scripts/train.py --model <id> --disclosure <subset> --seed <seed>
scripts/evaluate.py, scripts/dm_vs_baseline.py, scripts/compare_runs.py
scripts/experiments/e1_llm_forecast/run_inference.py run --variant d4_fused ...   # D4 generations, on GPU (see README_BOX.md there)
```

The filing text is fetched from SEC EDGAR by accession number; the index is the
exact pull list. Realised-volatility labels are computed from CRSP total returns
by the labelling code. They are reproducible but not redistributable.

## Withheld under the CRSP/WRDS licence

- Realised-volatility labels, daily returns, price features (`feature_rv_*`) and
  the per-row predictions of the trained and price models. Each
  `results/runs/*/predictions.parquet` file carries the label in plain form, so
  the prediction files are not released.
- The S&P 500 membership intervals and the point-in-time PERMNO–CIK link
  windows. Both contain CRSP identifiers and dates; `scripts/ingest_wrds.py`
  rebuilds them from a WRDS export.
- The per-filing return-match file `results/tables/_realized_returns.parquet`.
  The SHAR baseline has forecasts only for the filings whose return match the
  file flags as reliable, and the firm-identity and price-pool references are
  fitted on the rows where all five price models have forecasts. Recomputing
  these references, the all-three count or any analysis on the same rows
  therefore needs the file, and the economic-value analyses read its forward
  returns. Many other analyses do not need it. Examples are the
  recalibrated-HAR grid, the standalone comparisons, the pooled test, the
  masking share, the item-code control and the prompted-model probes. The
  paper-to-script map in `../README.md` marks the analyses that need the file.
  The step that built it is not part of the released code.
- The generations of the D4 arm, whose prompts contained CRSP-derived
  volatility lags (see `raw_generations/EXCLUDED_ROWS.md`).

Apart from the return-match file, any holder of a CRSP/WRDS subscription can
regenerate all of these with the scripts above. The D4 generations need a GPU
and `scripts/experiments/e1_llm_forecast/run_inference.py` with
`--variant d4_fused`.

## Attribution (required by CRSP and WRDS terms)

- Volatility labels: "Calculated (or Derived) based on data from CRSP © 2026
  Center for Research in Security Prices, LLC."
- "Wharton Research Data Services (WRDS) was used in preparing this work. This
  service and the data available thereon constitute valuable intellectual
  property and trade secrets of WRDS and/or its third-party suppliers."
