# Tuned-challenger (HPO) arm: design specification

[Release note: Only part of this design was carried out. Two searches reached the test evaluation, FinBERT on the long-form panel (T1a) and FinBERT on the event-driven panel (T1c). The test families are therefore 6 standalone cells and 6 combination cells, all scored against recalibrated HAR (`configs/pretest_evaluation_protocol.md` §3 and §4(i), and Table S5(a) in S12 of the technical supplement). The tuned arm was not scored against the firm-identity reference or the price pool. Track B was not run. The two families of 6 replace the ≈51 + ≈51 + ≤12 Holm family in section 3 below. The validation recheck of input strategies S2, S3 and S4 under the winning configuration was not run either (§4(ii) of the same protocol). Where the text below says that both tracks, per-seed results, a joint Holm sensitivity or the selection diagnostics are reported, it describes the design and not the released results in `results/tables/hpo_test_eval.md`. The tuned arm averages its three seeds in log space, the rule under which its winners were selected. The main grid averages seeds arithmetically (`scripts/analysis/m1_ensemble_primary.py`), so the statement in section 3 below that the A2/C/D arms use the same definition does not hold.]

This note describes the pre-registered tuned-challenger arm. Its registered
fields (search space, selection rules, Holm families, exclusions and the
degradation ladder) are in `configs/hpo_arm.yaml`, which was fixed by the
`hpo-prereg` tags listed in `release/tag_manifest.txt` before any test row was
scored. The results are in `results/tables/hpo_test_eval.md`.

The arm tests whether the standalone null (no challenger beats HAR-RV) is an
artefact of under-optimisation. It also trains with a QLIKE-aligned objective,
so that the loss used for training matches the loss used for evaluation, and it
forms its own enumerated Holm family.

---

## 1) Scope and search space

### 1.1 Models included (for each spectrum stratum, the best validation representative under the fixed recipe)

| # | Model | Panel | Target parameterisation (stratum) | Search budget | Coverage bound (95% confidence) |
|---|------|------|----------------------|---------|------------------|
| T1a | C2 FinBERT-S1 | long-form | levels (log-RV) | 32 Sobol configurations | top-9% |
| T1b | C2 FinBERT-S1 | long-form | **firm-demeaned** (Δln RV vs firm training mean) | 16 configurations (warm-started from the levels winner) | top-17% |
| T1c | C2 FinBERT-S1 | event-driven | levels | 24 configurations | top-12% |
| T1d | C2 FinBERT-S1 | event-driven | firm-demeaned | 12 configurations | top-22% |
| T2 | C5 frozen embedder heads (e5-mistral, gte-qwen2, qwen3 -- all three) | both panels | levels | ridge closed-form full grid + MLP 48 random | grid exhaustive |
| T3 | D2 gated fusion + D1 concat-MLP | both panels | levels | 48/32 random respectively | top-6%/9% |
| T4 | C4 Longformer-4096 | long-form only | levels | **16 configurations × {h=5, h=20} searched independently**, h=10 inherits the h=5 winner | top-17% |
| T5 | B1/B2 TF-IDF/BoW ridge (including delta-text variants) | both panels | levels | CPU full grid (α 13 points × n-gram {1,1-2} × min_df {5,20,100} × sublinear-tf) | exhaustive |

**Longformer.** T4 uses 16 configurations, the full training set, and searches
**h=20 (the cell where the fixed recipe does worst, -32.5%, and where tuning
headroom is most plausible) independently**. The effective batch is reached by
gradient accumulation, which is declared equivalent, so that batch 128 is
feasible within 40GB of GPU memory.

**Input strategies.** The input strategies S1-S4 are benchmark-defining
dimensions, not hyperparameters. Once the FinBERT long-form winning
configuration is frozen, S2/S3/S4 are re-checked on validation with a single
seed under that configuration (≈14 A100-h); if some S* overtakes S1 on
validation, it replaces S1 in the 3-seed retrain (the switching rule depends on
validation only). The event-driven re-check runs only if long-form flips.

**Exclusion list (one reason each).** C1/C3 are dominated by FinBERT in every
cell at the same stratum and the same input (C3 long-form is re-run only if it
leads); B3/B4 dictionary methods have no substantive hyperparameters (the linear
head is folded into the B-family grid); C6 prompted Qwen3-32B has no
gradient-trained parameters and its prompt space is unbounded, so it is not
searched (the elicitation-sensitivity arm covers prompt variation); D4's
trainable parts are covered by D1/D2.

### 1.2 Search space (in `configs/hpo_arm.yaml`, unchanged after the tag)

**8 dimensions shared by T1/T4:**
- lr: log-uniform [5e-6, 1e-4] (brackets the fixed recipe's 8e-5 and the 1e-5 commonly used in the literature)
- head LR multiplier: {1, 10}
- weight decay: log-uniform [1e-4, 0.3]
- head: {linear, MLP-256-GELU}; head dropout: {0.0, 0.1, 0.3}
- **layer freezing: {full fine-tune, top 4 layers only, frozen-encoder linear probe}** (regularisation and freezing as remedies for overfitting)
- effective batch: {32, 128} (Longformer via gradient accumulation)
- **training objective: {MSE-on-log-RV, QLIKE-aligned (variance scale, softplus output, ε=1e-8 floor, gradient clipping)}**, so that training with squared error while evaluating with QLIKE is one option in the search rather than a fixed choice
- epochs is not a search dimension: ≤15, val-fit QLIKE early stopping (patience 3), the same mechanism as the fixed recipe

**T2 C5 heads:** ridge α ∈ 10^{-3..5} 15-point log grid (closed form, CPU); MLP: depth {1,2} × width {128,256,512} × dropout {0,0.1,0.3} × lr log-U[1e-4,1e-2] × wd {0,1e-4,1e-2} × objective {MSE, QLIKE}.
**T3 D2/D1:** the table above minus layer freezing, D2 adds gate hidden layer {64,128,256}, gate initialisation {price-prior, uniform}, text-branch L2 {0,1e-4,1e-2}.

**Coverage bound.** If a configuration that beats HAR exists, with 95%
confidence it occupies less than 9% of the declared space (FinBERT long-form).
This is a sampling-level bound; the risk that ASHA promotion discards such a
configuration early is reduced by the deeper rungs (see §2).

---

## 2) Selection rules and leakage prevention

### 2.1 ASHA

- Algorithm: fixed-seed (sampler seed 2026) Sobol/random sampling + deterministic ASHA. **No BO/TPE**: the search has no adaptive experimenter degrees of freedom and can itself be pre-registered.
- **Rungs {2, 5, 15} epochs (Longformer {2, 5, 10}), η=3.** Shallower rungs ({1,4,12}, η=4) would systematically discard slow-starting configurations such as low-lr full fine-tuning and frozen encoders. The deeper rungs cost about +40% of T1 search compute.
- Promotion metric: the **vol-unit val-fit QLIKE** at that horizon (consistent with the paper's primary convention; variance-unit is recorded only, never used for selection).
- event-driven rung-0 uses a pre-declared 30% temporally stratified subsample (the subsample only affects which configurations stop early, never the winner's final training data).
- Selection granularity: per (model × panel × stratum × horizon), which is more generous to the challenger.

### 2.2 Three-level validation split and top-2 seed verification

- **val-fit (2020-01~2021-06):** in-rung promotion + early stopping.
- **val-select (2021-07~2021-12):** final configuration ranking, out-of-sample with respect to search-time early stopping, so configuration selection and early stopping do not use the same validation rows.
- **top-2 seed verification:** because val-select covers only six months and single-seed noise is large, the top 2 configurations by val-select ranking are each retrained with all 3 seeds (early stopping uses the full validation window as in the main protocol, reusing the existing pipeline unchanged; this reuses val-select information mildly, and the firewall that matters is the test split). The winner is **whichever has the lower val-select QLIKE for the 3-seed ensemble**; averaging over seeds removes most of the selection noise. Longformer and the demeaned strata take top-1 (for compute reasons).
- Tie-break rule: lower lr first, then higher weight decay.
- **Diagnostics (always reported):** val-select→test rank correlation over all max-rung trials, the generalisation gap of the winner against the median configuration, and the winner's ranking per validation year (2020-21 includes the COVID period).

### 2.3 Dual-track selection

The same trial pool, two mechanical argmins, both pre-registered, both reported:
- **Track A (standalone):** argmin of the model's standalone QLIKE on val-select, which tests the 0/180 standalone null.
- **Track B (combination steelman), applied only to FinBERT-levels on both panels and to D2:** for each max-rung trial, using the f_Ufirm design ([1, log f_A2, log firm-mean-val-RV, log f_text], weights fitted on val-fit), argmin over val-select of QLIKE(f_Ufirm) − QLIKE(f_Rfirm), which **optimises the challenger directly against the firm-identity-augmented reference**. If the Track B winner is the same as Track A's, the retrains are merged (the budget is counted as an upper bound assuming no merge).

### 2.4 Leakage prevention

- The data manifest consumed by the HPO harness **physically excludes** the features and labels of the 2022-25 test years, and every trial records the manifest hash, so the exclusion can be checked per trial.
- Conditional retraining rule (validation only): Longformer and the demeaned strata get a full 3-seed retrain only if tuned validation loss beats the fixed recipe's; otherwise the fixed recipe is retained and reported as having no validation headroom.
- **Registration:** `configs/hpo_arm.yaml` and this design were committed with a dated git tag before any test evaluation (`release/tag_manifest.txt`).
- **QLIKE loss engineering:** the QLIKE loss carries unit tests (numerical stability and the variance-to-log-space conversion used by the recalibration pipeline), and a 2-trial end-to-end smoke test ran first. Pre-registered fallback: if more than 30% of a cell's QLIKE-loss trials are NaN or divergent, that cell's loss dimension collapses back to MSE and this is reported (a validation-only decision).

---

## 3) Seeds and how the arm enters the protocol

- **Search phase:** single seed 2026 (pre-registered, never swapped post hoc; standard practice with ASHA; seed noise is absorbed by the top-2 verification and the retrains).
- **Final runs:** each winning configuration is retrained from scratch with 3 seeds (2026/2027/2028), **primary = seed-ensemble (mean of the three seeds' log-forecasts)**, the same definition as for the A2/C/D arms; per-seed results are reported separately.
- **No new code paths into the protocol:** the tuned models produce a new `results/runs/` directory, which goes through the existing `forecast_combination.py` log-space recalibration → reference interval (recalibrated HAR / firm-identity reference) → maximal price pool → label-shuffle and within-date placebos → day-clustered DM (HAC lag h−1, HLN) → Holm.
- **Placebo gate (especially for Track B):** the Track-B winner is selected against the combination objective and therefore has the strongest incentive to learn the identity shortcut. Its seed-ensemble must pass both placebos before it counts as a win; a failure is recorded as an artefact.
- **Multiplicity:** the original 180/69 family is unchanged and its denominator does not change; the tuned arm forms its own pre-registered Holm family (enumerated in the yaml: standalone ≈51 items + cascade ≈51 items + Track-B ≤12 items); a joint primary+tuned Holm is reported as a sensitivity only.
- The earlier single-seed tuned arm (lr + early stopping) is treated as a **pilot**, and the registration discloses that its null result had already touched the test split. A prior null can only lower the incentive to run a larger search; it does not shape the space towards the null. The new space strictly contains the pilot space and adds freezing, weight decay, the head choice and the QLIKE objective.

---

## 4) What the arm does not do (all part of the registration)

1. **Do not search the C6 prompt space** (unbounded; the elicitation-sensitivity arm covers prompt variation).
2. **Do not re-search the full S-strategy matrix**: only the validation re-check under the winning configuration (switching rule pre-registered).
3. **Do not change the data windows, panel definitions, splits or evaluation metrics**: they are benchmark definitions.
4. **Do not widen the search space post hoc**: the space was made generous at declaration time (bracketing 8e-5 and 1e-5, including freezing and the QLIKE objective) and is not changed afterwards; deviations forced by crashes or out-of-memory errors are logged item by item and reported.
5. **Do not use adaptive search algorithms** (BO/TPE): fixed-seed sampling and deterministic promotion leave the search itself with no experimenter degrees of freedom.
6. **The test split is touched only once**: the test evaluation of each final-run cell is irrevocable and may not be dropped post hoc; the harness physically excludes test (manifest hash auditable per trial).
7. **Do not change the original Holm family**: the original 69/180 denominator is frozen and the tuned arm forms its own family; all cells of the new arm are reported.
8. **Do not hide the pilot**: the single-seed tuned arm and its test null are disclosed together with the argument about the direction of the bias.
9. **Do not exempt the Track-B winner from any gate**: the placebos and the identity reference apply to it as to every other cell.
10. **Both selection tracks are reported**: there is no choice of track after the fact.
