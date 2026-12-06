# Rows excluded from this release

Two sets of rows were removed from the released directories. In both cases the
rows are removed rather than edited, so every released `raw_output` is the
model's output as stored by the inference code (its first 2,000 characters, see
`README.md`). Other generations that are not in this release are listed in
`README.md`.

## D4 arm: 51,229 rows

The D4 arm (variant `d4_fused`, run id `D4_llmfused`) used the C6 prompt plus
the filer's annualised realised volatility over the previous 1, 5 and 22 trading
days. Those three values are computed from CRSP returns, and some D4 outputs
repeat them verbatim, so the D4 strings carry CRSP-derived values that may not be
redistributed.

The D4 rows were stored in `raw/` alongside the C6 rows, one D4 and one C6
generation per filing. All 51,229 D4 rows have been removed. The 205 shards in
`raw/` now hold only the 51,229 C6 (`c6_text`) rows, and the release as a whole
holds 556,992 generations in 1,221 shards (608,221 before the removal).

D4's results in `results/tables/` are aggregate statistics and are unchanged.

## Non-English reasoning text: 8 rows

8 generations from `raw_elic_think/` were dropped because their `raw_output`
contains non-English text, which the model emitted in its own reasoning. The
released files are English-only.

| shard | rows dropped | rows before | rows now |
|---|--:|--:|--:|
| `raw_elic_think/part-00001.parquet` | 2 | 500 | 498 |
| `raw_elic_think/part-00002.parquet` | 2 | 500 | 498 |
| `raw_elic_think/part-00003.parquet` | 1 | 500 | 499 |
| `raw_elic_think/part-00005.parquet` | 1 | 500 | 499 |
| `raw_elic_think/part-00007.parquet` | 2 | 500 | 498 |

The parsed forecasts for these 8 filings are still used in
`results/tables/elicitation_sensitivity.{csv,md}`; only the verbatim strings are
withheld.
