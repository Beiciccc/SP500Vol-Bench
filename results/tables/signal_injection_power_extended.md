# Extended signal-injection power curve for the full conjunction

ORACLE INJECTION (test labels by design; power calibration, never a forecast). Same machinery as signal_injection_power.py; one 69-cell Holm family per (stage, target), the committed family rule (the 2/3/5% families were added post hoc); detection = clustered DM < 0 and Holm p < .05; conjunction = detected at all three stages. Gate: the committed targets reproduce signal_injection_power.csv exactly (kappa max diff 6.9e-18, 0 verdict mismatches).

| injected level (rel-QLIKE at the HAR stage) | HAR stage | firm-identity stage | maximal pool | full conjunction | conjunction, 8-K cells | conjunction, 10-K/Q cells | calibration converged |
|---|--:|--:|--:|--:|--:|--:|--:|
| 0.3% | 12/69 | 7/69 | 6/69 | **2/69** | 2/24 | 0/45 | 69/69 |
| 0.5% | 20/69 | 11/69 | 12/69 | **6/69** | 4/24 | 2/45 | 69/69 |
| 1.0% | 41/69 | 20/69 | 19/69 | **13/69** | 8/24 | 5/45 | 69/69 |
| 2.0% | 62/69 | 29/69 | 36/69 | **22/69** | 12/24 | 10/45 | 69/69 |
| 3.0% | 68/69 | 29/69 | 52/69 | **26/69** | 15/24 | 11/45 | 69/69 |
| 5.0% | 68/69 | 32/69 | 60/69 | **28/69** | 16/24 | 12/45 | 69/69 |

Per-cell 80%-power MDE at the HAR stage (committed, signal_injection_power.md): median 0.82%.
