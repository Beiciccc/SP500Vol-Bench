# Learnable-signal power curve for the full conjunction (post hoc)

ORACLE INJECTION, power calibration only. A synthetic text forecast log f_synth = log f_R + delta*s + sigma*e carries a firm-orthogonal signal s (within-firm demeaned log residual of recalibrated HAR) in validation AND test, with noise sigma*e matched to the real text's validation deviation from f_R; all references refitted on validation, frozen on test; delta bisected so the HAR-stage test improvement hits each target. Detection, Holm families and conjunction as committed. Gate: no-text references reproduce the committed losses (max diff 2.6e-16).

| injected level | HAR stage | firm-identity stage | maximal pool | full conjunction | 8-K cells | 10-K/Q cells | committed test-only design: conjunction | converged |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| 0 (noise only: sanity check) | 0/69 | 0/69 | 0/69 | **0/69** | 0/24 | 0/45 | — | 69/69 |
| 0.3% | 5/69 | 6/69 | 6/69 | **4/69** | 4/24 | 0/45 | 2/69 | 69/69 |
| 0.5% | 9/69 | 11/69 | 9/69 | **8/69** | 8/24 | 0/45 | 6/69 | 69/69 |
| 1.0% | 23/69 | 22/69 | 22/69 | **20/69** | 20/24 | 0/45 | 13/69 | 69/69 |
| 2.0% | 27/69 | 29/69 | 29/69 | **27/69** | 23/24 | 4/45 | 22/69 | 69/69 |
| 3.0% | 30/69 | 33/69 | 33/69 | **29/69** | 23/24 | 6/45 | 26/69 | 69/69 |
