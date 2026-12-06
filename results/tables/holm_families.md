# Holm families — enumeration (release documentation)

The main families of the paper and of several dated audits, with where each was declared.
Holm correction runs within each family, and families are never pooled.
A row can hold several families of the same form. For example, F1 and F2 each hold nine panel families of 20, and F14 holds two families of 8 per text model, one for the combination increment and one for the identity-controlled residual.
The Yelp audit (F15) applies no Holm correction, and each of its steps is reported on its own.
Other analyses correct within the families that their own tables state. Examples are the zero-text comparisons (Holm over six, day_weighted_cis_and_spec_sensitivity.md), the date-and-ticker reference (llm_contamination.md), the VIX control (vix_control.md), the post-cutoff strata (postcutoff_effects.md), the pooled test (Holm over its three subfamilies, omnibus_m1.md), the tuned arm (hpo_test_eval.md), the Kogan-style design (kogan_dissolve.md), the excerpt-parity test (c5x_input_parity.md) and the cross-family probes (crossfamily_gemma27.md, crossfamily_llama70*.md and crossfamily_mistral24.md). The Yi-1.5-34B and Phi-4-14B probes in crossfamily_llm.md carry raw p-values only.
"Declared" cites the evaluation protocol, the pre-registration record, or the committed script or table that fixed
the family before scoring.

| # | family | size | members | declared in | carried by |
|---|---|---|---|---|---|
| F1 | Standalone leaderboard | 9 × 20 | challenger-vs-A2 squared-error DM. One family per panel, that is per disclosure set (10-K/Q, 8-K, both) and horizon, each over the 20 challengers (180 comparisons in all) | m1_clustered.py, Holm within each panel (technical supplement, Table S2(b)) | dm_pairwise_clustered.csv |
| F2 | Standalone variance-unit | 9 × 20 | the panel families of F1 under variance-unit QLIKE. The text and fusion verdict is read from the 153 text and fusion comparisons in these families, and the other 27 comparisons belong to the three price models | variance_unit_cascade.py, Holm within each panel (technical supplement, Table S2(b)) | variance_unit_standalone180.csv |
| F3 | M1 primary (69-cell) | 69 | combination cells, vol-unit, seed-ensemble | evaluation protocol (paper, Protocol section) | m1_ensemble_primary.csv |
| F4 | M1 variance-unit | 69 | F3 under variance-unit QLIKE | evaluation protocol (sensitivity) | m1_variance_unit |
| F5 | Firm-identity reference | 69 | F3 vs identity-augmented reference; battery = 4 specs, each its own 69-family | evaluation protocol (paper, Protocol section) | firm_identity_control/_ensemble.csv |
| F6 | Maximal pool | 69 | F3 vs 5-model pool reference | evaluation protocol (paper, Protocol section) | maximal_reference_ensemble.md |
| F7 | Residual symmetric family | 12 | 12-cell two-sided family for the 8-K residual | residual_symmetric_holm.py, before scoring (no dated record) | omnibus/residual tables |
| F8 | Earnings-window control | 3 | C6 ED h∈{5,10,20} vs firmID+Item-2.02 reference | prereg-rfa (configs/prereg_residual_family_audit.md) | itemcode_control.csv |
| F9 | Deployable FIXED | 75 | pooled DM per cell, fixed val-frozen scheme | declared pre-inspection in deployable_combiner.md | deployable_combiner.csv |
| F10 | Deployable EXPANDING | 75 | pooled DM per cell, expanding scheme | same | same |
| F11 | Anonymisation, per arm | 6 | 3 horizons × 2 references, per executed arm (c6, c2) | prereg-ea v1.0/v1.4 | anon_arm.csv |
| F12 | Range-based PK / GK | 69 each | cascade rungs under Parkinson / Garman-Klass labels, per rung per proxy | prereg-cd v1.0 | rangebased_cascade.csv |
| F13 | Public-variant panels | as F1/F3 | panels B/C replicate the F1/F3 family structures | prereg-h v1.0 | public_variant_cascade.csv |
| F14 | MAEC audit | 3 × 2 × 8 | two families per text model (TF-IDF ridge, ridge on frozen Qwen3-Embedding-8B embeddings, prompted Qwen3-32B), one for the combination increment and one for the identity-controlled residual, each over 4 horizons × 2 references, with call-date clustered DM. The paper's count of 0 of 24 reads the three residual families. The shifted alignment repeats all six families as a sensitivity. Probe rows are diagnostic and enter no family | prereg-maec §6.2 | maec_audit.md |
| F15 | Yelp cascade | no Holm | 5 steps × 2 horizons (1 and 3 months), each step against its own reference, with month-clustered DM. No Holm correction is applied, because each step is reported on its own. The label-shuffle placebo is the primary gate | yelp_protocol.py (gates G1–G5) | yelp_cascade.md |

Notes: (i) placebo gates (label-shuffle, |DM|<2) are applied AFTER Holm within the same family —
"genuine" = DM<0 ∧ Holm<.05 ∧ placebo-clean. (ii) Not-executed / retired arms carry no
tests and never enter a family (prereg-ea v1.4/v1.5). (iii) The n/a rule affects share estimands
only, never family membership (v1.4 clarification).
