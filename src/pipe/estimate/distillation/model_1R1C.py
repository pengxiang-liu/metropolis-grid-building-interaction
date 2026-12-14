# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""Indoor-state 1R1C model with one hourly equivalent external resistance.

Envelope and known ventilation are merged by conductance-weighted boundary
temperature. Only envelope conductance is fitted; ventilation remains a
known hourly input.
"""

import numpy as np

from . import model_common as common


RC_PARAMETERS = ["C", "H_envelope", "g_internal", "g_solar"]


# ----------------------------------------------------------------------- #
# discretize one hourly equivalent total conductance
def discretize_rc(parameters, data):
    h = parameters["H_envelope"] + data["H_vent"].to_numpy(dtype = float)
    return common.discretize_rc(parameters["C"], h)


# ----------------------------------------------------------------------- #
# simulate the merged branch without rounding its equivalent boundary
# temperature
def simulate_rc(parameters, data, initial, enduse, controlled = True):
    a, b = discretize_rc(parameters, data)
    forcing = (
        parameters["H_envelope"] * data["T_out"].to_numpy()
        + data["H_vent"].to_numpy() * data["T_vent"].to_numpy()
        + parameters["g_internal"] * data["Q_internal"].to_numpy()
        + parameters["g_solar"] * data["Q_solar"].to_numpy()
        + data["Q_HVAC_fixed"].to_numpy()
    )
    return common.simulate_rc(data, initial, a, b, forcing, enduse, controlled)


# ----------------------------------------------------------------------- #
# identify envelope conductance, effective capacity and gains with known
# ventilation
def fit_surrogate_model(data, properties, periods, enduse, segments):
    parameters = common.initialize_parameters(
        properties, periods, "1R1C", "H_envelope", enduse
    )
    common.initialize_season(
        parameters, data, enduse, segments, ["T_reference"]
    )
    sign = "+" if enduse == "heat" else "-"
    parameters["equation"] = (
        "C*dT/dt = H_total(t)*(T_external(t)-T) "
        "+ g_internal*Q_internal + g_solar*Q_solar "
        f"+ Q_HVAC_fixed {sign} kappa_{enduse}*P_{enduse}"
    )
    parameters["schedule"].update({
        "ventilation": ["H_vent", "T_vent"],
        "equivalent_branch": ["H_total", "R_total", "T_external"],
        "H_total": "H_envelope+H_vent",
        "T_external": "(H_envelope*T_out+H_vent*T_vent)/H_total",
        "R_total": "1/H_total; H_total=0 denotes an open branch",
    })
    parameters["assumptions"].append(
        "Only H_envelope is fitted; hourly ventilation is not absorbed "
        "into it. Ventilation and supply temperature remain "
        "fixed under the deviation equation."
    )
    fixed_transfer = data["H_vent"] * (
        data["T_vent"] - data["T_reference"].to_numpy()
    )
    return common.fit_surrogate_model(
        data, properties, periods, parameters, RC_PARAMETERS,
        fixed_transfer, simulate_rc
    )


# ----------------------------------------------------------------------- #
# reconstruct the indoor state and equivalent external branch
def reconstruct_surrogate(data, parameters):
    result = common.reconstruct_surrogate(
        data, parameters, simulate_rc, discretize_rc
    )
    if parameters["H_envelope"] is not None:
        h = parameters["H_envelope"] + data["H_vent"].to_numpy()
        result["H_total"] = h
        result["R_total"] = np.divide(
            1.0, h, out = np.full(len(data), np.nan), where = h > 0
        )
        boundary = (
            parameters["H_envelope"] * data["T_out"]
            + data["H_vent"] * data["T_vent"]
        )
        result["T_external"] = np.divide(
            boundary.to_numpy(), h,
            out = np.full(len(data), np.nan), where = h > 0
        )
    else:
        result[["H_total", "R_total", "T_external"]] = np.nan
    return result
