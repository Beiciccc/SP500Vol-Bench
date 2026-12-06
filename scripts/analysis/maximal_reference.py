"""Helpers for the maximal-price reference.

The maximal reference is the validation-fitted log-space OLS combination of all
five price models:

    f_R* = exp( a + b2*log fA2 + b6*log fA6 + b3*log fA3 + b4*log fA4 + b5*log fA5 )
    f_U* = f_R* design + g*log f_text

with every coefficient fitted on split=="val" only and applied frozen to test.
This module holds the fit/apply step and the price-panel loader shared by
kogan_dissolve.py and pool_frontier_audit.py. The maximal-reference tables
themselves are written by maximal_reference_firm_control.py (single seed) and
basis_alignment_ensemble.py (seed ensemble).
"""
import sys

import numpy as np

sys.path.insert(0, "scripts/analysis")
import forecast_combination as fc

EPS = fc.EPS
KEY = fc.KEY
PRICE_MODELS = ["A2_har_rv", "A6_shar", "A3_garch", "A4_egarch", "A5_arima"]


def fit_apply_log(yv, Xv_list, Xt_list):
    """Val-fit log-space OLS of log y on [1, log f1, ..., log fk]; apply frozen to test."""
    ly = np.log(np.clip(np.asarray(yv, float), EPS, None))
    Lv = [np.log(np.clip(np.asarray(x, float), EPS, None)) for x in Xv_list]
    Lt = [np.log(np.clip(np.asarray(x, float), EPS, None)) for x in Xt_list]
    Xv = np.column_stack([np.ones(len(ly))] + Lv)
    beta = fc.ols(ly, Xv)
    Xt = np.column_stack([np.ones(len(Lt[0]))] + Lt)
    return np.exp(Xt @ beta), beta


def load_price_panel(disc):
    """A2 base (labels, days) merged with all other price-model forecasts on KEY."""
    base = fc.load("A2_har_rv", disc)[
        ["split"] + KEY + ["label_realised_vol", "filing_time_utc",
                           "effective_trading_day", "prediction_realised_vol"]
    ].rename(columns={"prediction_realised_vol": "f_A2_har_rv"})
    for pm in PRICE_MODELS[1:]:
        f = fc.load(pm, disc)[KEY + ["prediction_realised_vol"]].rename(
            columns={"prediction_realised_vol": f"f_{pm}"})
        base = base.merge(f, on=KEY, how="inner")
    return base
