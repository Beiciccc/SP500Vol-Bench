# Running the prompted-LLM arms (C6_llmtext, D4_llmfused)

The C6 and D4 arms need no training: they are zero-shot batch inference over
**51,229 validation and test filings x 2 prompt variants = 102,458 generations**
(one generation covers all three horizons, 5/10/20 days). `c6_text` sees filing
text only; `d4_fused` adds the filer's recent realised volatility, so building its
prompts needs the CRSP-derived features.

## 0. Hardware and model

The paper's C6 and D4 runs used **full-precision Qwen3-32B in bf16 with tensor
parallelism over two GPUs** (`--model Qwen/Qwen3-32B --tp 2`; the run configs in
`release/run_configs/C6_llmtext_*.json` record the model). `run_inference.py`
defaults to the int4 AWQ checkpoint on one GPU (`Qwen/Qwen3-32B-AWQ`, `--tp 1`),
which fits a single 48 GB card; that setting was used for early pilots and gives
a different model, so pass the two flags above to reproduce the paper.

| | |
|---|---|
| GPUs | 2 x 40 GB or larger for bf16 Qwen3-32B at TP=2 (one 48 GB card is enough for the AWQ checkpoint) |
| CUDA | >= 12.1, driver >= 535 |
| Disk | ~150 GB: model weights, text cache 3.3 GB, manifest 0.14 GB, raw outputs < 1 GB, Python environment |
| RAM | >= 64 GB recommended (text streaming is chunked; peak resident prompts ~2-3 GB) |

Qwen3 has no separate -Instruct model: the runner uses `Qwen/Qwen3-32B` and
disables thinking mode via `enable_thinking=False`, which gives instruct
behaviour.

## 1. Inputs

```
scripts/experiments/e1_llm_forecast/                      # this directory (prompt.py, run_inference.py)
results/e1_llm_forecast/manifest_valtest.parquet          # built by run_inference.py build-manifest
$SP500VOL_DATA_ROOT/processed/_text_cache/filing_texts.parquet
```

Build the manifest with
`python scripts/experiments/e1_llm_forecast/run_inference.py build-manifest`;
it needs `results/runs/A2_har_rv_full_combined_seed2026/` and the aligned
parquet. If inference runs on a separate GPU machine, copy the manifest, the text
cache and this directory there and point `SP500VOL_DATA_ROOT` at the cache root.

## 2. Environment

```bash
uv venv ~/e1venv --python 3.11 && source ~/e1venv/bin/activate
uv pip install "vllm>=0.8" pandas pyarrow scipy "transformers>=4.51"   # 4.51+ for Qwen3
uv pip install "huggingface_hub[cli]"
huggingface-cli download Qwen/Qwen3-32B
```

A Hugging Face mirror is optional. No script sets `HF_ENDPOINT`, so export it
only if huggingface.co is unreachable.
Sanity check: `python -c "import vllm; print(vllm.__version__)"`.

## 3. Sequence: pilot, go/no-go, full run

To rerun the released prompt, skip the pilot and the go/no-go gate and start
with the full run (3.3). The pilot and the gate were an engineering pre-check
and are not part of the audit. The pilot takes its 500 filings from the test
split, and gates 3 and 4 read their test labels. The repository records no
pilot outcome. The status note at the top of `go_no_go.md` gives the details.

The runner **checkpoints a parquet part-file every 500 filings and resumes
automatically** (it skips `(text_path, variant)` pairs already done), so a crash
or preemption only costs the current chunk.

### 3.1 Pilot (500 test filings, both variants)

```bash
python scripts/experiments/e1_llm_forecast/run_inference.py run \
    --manifest results/e1_llm_forecast/manifest_valtest.parquet \
    --model Qwen/Qwen3-32B --tp 2 --variant both \
    --pilot 500 --out-dir <raw pilot dir> --checkpoint-every 250
```

### 3.2 Go/no-go

The gate needs `results/runs/A1_hv_*`:

```bash
python scripts/experiments/e1_llm_forecast/postprocess.py pilot-eval \
    --raw-dir <raw pilot dir> --manifest results/e1_llm_forecast/manifest_valtest.parquet
```

The gates and the guidance for prompt iteration are in **`go_no_go.md`**, kept
as originally written. Neither is needed to rerun the released prompt (see the
start of this section).

### 3.3 Full run (both variants, all 51,229 filings)

```bash
python scripts/experiments/e1_llm_forecast/run_inference.py run \
    --manifest results/e1_llm_forecast/manifest_valtest.parquet \
    --model Qwen/Qwen3-32B --tp 2 --variant both \
    --out-dir <raw full dir> --checkpoint-every 500
```

The run can be split across two machines with `--subset event_driven` (39,322
8-Ks, short prompts) and `--subset long_form` (11,907 10-K/Qs, long prompts). Part
file names can collide, so write each subset to its own `--out-dir` and rename the
parts of one of them (for example with an `lf-` prefix) before merging;
`postprocess.py` reads every `part-*` file it finds.

### 3.4 Run time

The manifest holds **~132M prompt tokens per variant** (8-K median ~600 tokens;
10-K/Q capped at ~6k tokens), and each generation emits ~120 tokens. vLLM offline
inference is prefill-dominated; on one A100-80G the AWQ checkpoint processes
roughly 5-8k prompt tokens per second, about 5-7 hours per variant. The runner
prints throughput and an ETA at every checkpoint.

## 4. Build the run directories

```bash
python scripts/experiments/e1_llm_forecast/postprocess.py build-runs \
    --raw-dir <raw full dir>   # writes results/runs/{C6_llmtext,D4_llmfused}_full_{long_form,event_driven,combined}_seed2026
```

The run directories follow the standard schema. Predictions cover validation and
test only (no training rows, documented in each `config.json`); the M1 combiner
`forecast_combination.log_combo` needs only those splits. Then run the M1
evaluation against A2 as for any other text model.

## 5. Options

* `--max-model-len 8192` (default): prompts are capped at ~6k tokens by `prompt.py`.
* `--max-tokens 120`: the JSON answer needs ~40 tokens.
* Guided JSON decoding is used when the installed vLLM exposes
  `GuidedDecodingParams`; otherwise plain decoding with a regex parse and one retry
  pass (both paths are tested with the mock generator).
* A run can be stopped and restarted at any time; it resumes from `--out-dir`.

## 6. Paths of the original GPU servers

Several scripts were written for the GPU servers used in the study, which
comments and messages call "box". Their server root was `/root/gpu-data`, with
the benchmark data (`SP500VOL_DATA_ROOT`) at `/root/gpu-data/sp500vol-data`, the
repository at `/root/gpu-data/repo`, the Hugging Face cache at
`/root/gpu-data/hf` and, where a script uses one, the Python environment at
`/root/gpu-data/venvs/main`. The launch scripts under `scripts/experiments/row*/`
and `scripts/box/` use this layout as their default. Environment variables
override it, as the comments in each script state. They are `REPO`, `PY`,
`SP500VOL_DATA_ROOT` and `HF_HOME`. The row 2 and row 3 launchers also take
`LOGDIR` and `MARK`, and `scripts/box/_ef_pilot.sh` takes `ROOT` instead.
Edit any path that a script fixes without such a variable.
`crossfamily_gemma27.py`, `crossfamily_llama70_probe.py` and
`elicitation_fairness.py` in `scripts/analysis/` fill in `SP500VOL_DATA_ROOT`
and `HF_HOME` from this layout, and switch Hugging Face to offline mode, only
when `/root/gpu-data` exists and the variables are unset. Where a docstring
sets `SP500VOL_DATA_ROOT=/data/sp500vol-data`, use the local data root instead.
