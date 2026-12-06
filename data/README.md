# Data directory

The pipeline writes its data here, or under `$SP500VOL_DATA_ROOT` if that is set
(in the shell, or in `.env`, which `build_dataset.py`, `ingest_wrds.py` and
`train.py` read). Nothing in this directory is committed except the `.gitkeep` markers
and the READMEs: the raw filings are bulky, and the market data and everything
derived from it are licensed CRSP data (see `../release/DATA_CARD.md`).

## Layout

```
data/
├── raw/                 # raw EDGAR filings: {form}/{cik}/{accession}.html
├── interim/             # parsed text and metadata per filing: {dataset}/{form}/{cik}/{accession}.{txt,json}
├── market/              # OHLCV cache from build_dataset.py, {dataset}_ohlcv.parquet (full_ohlcv.parquet for the full config)
│   └── crsp/            # CRSP daily return store (market_returns.parquet, daily_returns.parquet)
├── processed/           # aligned datasets, one directory per data config
│   ├── sample/          # from configs/data/sample.yaml
│   ├── full/            # from configs/data/full.yaml
│   └── _text_cache/     # filing-text cache read by the text models
├── universe/            # point-in-time S&P 500 membership and PERMNO-CIK links, built locally (see universe/README.md)
├── external/            # Loughran-McDonald master dictionary, downloaded separately
├── second-domain/       # MAEC (earnings_calls/) and Yelp (yelp/) inputs, unless SP500VOL_MAEC_ROOT or SP500VOL_YELP_ROOT is set; not redistributed
└── sample/              # placeholder
```

## Regeneration

The market data come from CRSP, so `scripts/ingest_wrds.py` (which needs a WRDS
export) must run first; it fills `universe/` and `market/crsp/`. Then:

```bash
cp .env.example .env       # set EDGAR_USER_AGENT
make data-sample           # 5 firms x 2023
make data                  # full S&P 500, 2010-2025
```

## Sizes (rough)

| Path | Sample | Full |
|---|---|---|
| `data/raw/` | ~200 MB | ~50–80 GB |
| `data/interim/` | ~50 MB | ~10–15 GB |
| `data/market/` | ~5 MB | ~500 MB |
| `data/processed/` | ~20 MB | ~5–10 GB |

## Provenance

`scripts/build_dataset.py` writes, next to each processed dataset, a
`_meta.json` (config hash, git commit, date range, forms, horizons and row
counts) and a `run_manifest.json` that lists every output file.
