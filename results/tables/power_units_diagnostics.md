# Power and unit diagnostics

## Why the test-only calibration plateaus

Cells whose firm (g_firm/g1 <= 0) or pool (g_star/g1 <= 0) validation weight on the real text has the opposite sign to the HAR-stage weight: 40/69 (firm 37, pool 7, both 4; 8-K 8, 10-K/Q 32).

| injected level | conjunction passes, blocked cells | conjunction passes, other cells |
|---|--:|--:|
| 0.3% | 0/40 | 2/29 |
| 0.5% | 0/40 | 6/29 |
| 1.0% | 0/40 | 13/29 |
| 2.0% | 0/40 | 22/29 |
| 3.0% | 0/40 | 26/29 |
| 5.0% | 0/40 | 28/29 |

## Learnable design: HAR stage vs full conjunction

| injected level | HAR stage | conjunction | 8-K HAR / conjunction | 10-K/Q HAR / conjunction |
|---|--:|--:|--:|--:|
| 0.3% | 5/69 | 4/69 | 5 / 4 of 24 | 0 / 0 of 45 |
| 0.5% | 9/69 | 8/69 | 9 / 8 of 24 | 0 / 0 of 45 |
| 1.0% | 23/69 | 20/69 | 21 / 20 of 24 | 2 / 0 of 45 |
| 2.0% | 27/69 | 27/69 | 23 / 23 of 24 | 4 / 4 of 45 |
| 3.0% | 30/69 | 29/69 | 23 / 23 of 24 | 7 / 6 of 45 |

## Volatility vs variance units on the primary rung (seed-ensemble, recalibrated HAR)

- vol-unit genuine cells: 38; variance-unit genuine: 20 (19 shared, 1 new).
- of the 38 vol-unit genuine cells: variance-unit rel% > 0 in 38, variance-unit DM < 0 in 38.
- median rel%: vol 1.736, var 1.781; median |DM|: vol 5.09, var 3.36.
- the 19 that lose the flag in variance units: raw p < .05 in 14; lost to the placebo gate (|placebo DM| >= 2) in 1.
