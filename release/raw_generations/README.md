# Prompted-LLM generations

1,221 parquet shards holding 556,992 generations from the prompted-LLM arms:
the C6 primary arm (prompted Qwen3-32B on 10-K/10-Q and 8-K filings), the
elicitation-sensitivity arms, the Llama-3.1-70B date-and-ticker contamination
probe, and the cross-family probes with their repeat runs. All generations are
for validation and test filings (2020–2025). One generation covers all three
horizons.

| Directory | Arm | Model | Filings | Shards | Rows |
|---|---|---|---|--:|--:|
| `raw/` | C6 primary | Qwen3-32B | 10-K, 10-Q, 8-K | 205 | 51,229 |
| `raw_yi/` | cross-family probe | Yi-1.5-34B-Chat | 10-K, 10-Q, 8-K | 103 | 51,229 |
| `raw_fam3/` | cross-family probe | Phi-4 | 8-K | 79 | 39,322 |
| `raw_mistral24/`, `raw_mistral24_s2027/`, `raw_mistral24_s2028/` | cross-family probe, three runs | Mistral-Small-24B | 8-K | 79 each | 39,322 each |
| `raw_gemma27/`, `raw_gemma27_s2027/`, `raw_gemma27_s2028/` | cross-family probe, three runs | Gemma-3-27B | 8-K | 79 each | 39,322 each |
| `raw_gemma27_pilot/` | validation pilot | Gemma-3-27B | 8-K (validation only) | 4 | 2,000 |
| `raw_llama70/`, `raw_llama70_s2027/`, `raw_llama70_s2028/` | cross-family probe, three runs | Llama-3.1-70B (AWQ int4) | 8-K | 79 each | 39,322 each |
| `raw_datefirm_llama70/` | contamination probe: filing metadata and ticker, no filing text | Llama-3.1-70B (AWQ int4) | 8-K | 79 | 39,322 |
| `raw_elic_para/` | elicitation sensitivity: two paraphrased prompts | Qwen3-32B | 10-K, 10-Q, 8-K | 16 | 8,000 |
| `raw_elic_rep1/`, `raw_elic_rep2/` | elicitation sensitivity: repeat decodes | Qwen3-32B | 10-K, 10-Q, 8-K | 8 each | 4,000 each |
| `raw_elic_think/` | elicitation sensitivity: reasoning mode | Qwen3-32B | 10-K, 10-Q, 8-K | 8 | 3,992 |

Repeat runs decode at temperature 0 without a sampler seed, so they differ only
through GPU kernel non-determinism. `raw_mistral24_s2027/` and
`raw_mistral24_s2028/` are byte-identical, and 61 of the 79 Gemma shards are
identical across the three Gemma runs; no Llama shard repeats.

## Generations not in this release

- The D4 arm, which added CRSP-derived price lags to the C6 prompt, is not
  included. Eight reasoning-mode generations were dropped because they contain
  non-English text. Both are documented in `EXCLUDED_ROWS.md`.
- The Qwen3-32B date-only and date-and-ticker probe generations were not
  retained. Their results are in the evidence tables
  (`results/tables/llm_contamination.md`).
- The prompt-adaptation pilot of the technical supplement (S3) ran
  Mistral-Small-24B and Gemma-3-27B with three prompt variants (V0 to V2) on the
  same 2,000 8-K validation filings. Its generations are not in this release,
  and the working repository does not hold them either. The few-shot variant V1
  shows the realised volatility of two validation filings as example answers.
  These are CRSP-derived labels, so the V1 generations would be withheld like
  D4 in any case. The pilot's results are in
  `results/tables/elicitation_fairness_pilot.json`. The sidecar file it names
  (`results/e1_llm_forecast/ef_pilot_sidecar.json`) holds per-filing labels and
  `feature_rv_22d` and is not released. A CRSP licensee can rebuild it with
  `scripts/analysis/elicitation_fairness.py --emit-sidecar`.
- The generations of the masking arm are not included in this release. They
  are prompted Qwen3-32B on the masked 8-K text and a control rerun on the
  unmasked text, 39,322 rows each. Their results are in
  `results/tables/anon_arm.md` and `results/tables/anon_share_ci.md`.
- The prompted-model outputs on the MAEC and Yelp panels, including their
  zero-content probes. These panels are not redistributed (see "External
  panels" in `../../README.md`).

## Schema

| Column | Content |
|---|---|
| `text_path` | path of the parsed filing text relative to the data root (`interim/full/<form>/<cik>/<accession>.txt`); the accession number joins to `../accession_index.csv` |
| `variant` | prompt variant (`c6_text`, `c6_datefirm`, `c6_para1`, `c6_para2`) |
| `model_name` | model identifier (see the table below) |
| `raw_output` | the model's output string as stored by `run_inference.py`, which keeps the first 2,000 characters; the parsed forecasts come from the full output |
| `vol_5d`, `vol_10d`, `vol_20d` | the parsed annualised volatility forecasts |
| `parse_ok`, `retry_used` | parsing status and whether a retry was needed |
| `prompt_chars` | prompt length in characters |
| `excerpt_source` | how the filing excerpt was chosen (`full`, `sections` or `head`; `none` for the contamination probe) |

The 2,000-character limit matters only in `raw_elic_think/`. There, 3,924 of
the 3,992 strings are cut at the limit. The final JSON answer is missing from
3,909 of them and incomplete in 13, so only 70 rows can be checked against the
parsed forecasts. In the other 17 directories every output is at most 469
characters long, and every row can be checked.

The `model_name` values are the identifiers the runs used. Some are local paths
on the GPU server.

| `model_name` | Model |
|---|---|
| `models/Qwen3-32B` | local copy of `Qwen/Qwen3-32B`, run in bf16 (see `scripts/experiments/e1_llm_forecast/README_BOX.md`) |
| `hugging-quants/Meta-Llama-3.1-70B-Instruct-AWQ-INT4` | public identifier: Llama-3.1-70B-Instruct with 4-bit AWQ weights |
| `unsloth/gemma-3-27b-it` | public identifier: a bf16 copy of `google/gemma-3-27b-it` |
| `mistral24_hfview` | local snapshot of `mistralai/Mistral-Small-24B-Instruct-2501` with `tekken.json` and `params.json` removed, so that vLLM loads the transformers tokenizer (`results/tables/crossfamily_mistral24.md`) |
| `models/Yi-1.5-34B-Chat` | local copy of Yi-1.5-34B-Chat |
| `models/Phi-4` | local copy of Phi-4 |

The prompts contain filing metadata and SEC filing text (or, for the
contamination probe, the metadata and the ticker instead of the text) and no
price data, so no CRSP-derived value appears in any column. The prompt templates and decoding settings are in
`scripts/experiments/e1_llm_forecast/` (`prompt.py`, `run_inference.py`).

## Using the generations with the analysis scripts

The analysis scripts read the generations from `results/e1_llm_forecast/`
under the same directory names. Link or copy each directory there, for example
`mkdir -p results/e1_llm_forecast` and then
`ln -s ../../release/raw_generations/raw_gemma27 results/e1_llm_forecast/raw_gemma27`.
The scripts also need the manifest `results/e1_llm_forecast/manifest_valtest.parquet`
and the per-run predictions of the CRSP-based runs, which a licensee builds
first (see `scripts/experiments/e1_llm_forecast/README_BOX.md`). The released
generations therefore save a licensee the GPU inference, not the CRSP steps.

## Licence

The generations are outputs of the third-party models listed above, and the
models' own licences apply to them where those licences cover outputs.
