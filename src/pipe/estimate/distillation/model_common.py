# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""Seasonal calibration, numerical routines and electric reconstruction.

Model modules supply conductance, forcing and metadata. This module does
not import either model or the distillation workflow.
"""

import numpy as np

from scipy.optimize import lsq_linear, least_squares


ENDUSE_SIGN = {"heat": 1.0, "cool": -1.0}
SEASONS = {"heat": "heating", "cool": "cooling"}


# ----------------------------------------------------------------------- #
# describe independent seasonal trajectories and their initial states
def initialize_season(parameters, data, enduse, segments, state_columns):
    parameters.update({
        "schema_version": 2, "enduse": enduse,
        "season": SEASONS[enduse], "segments": [],
    })
    for start, stop in segments:
        initial = data[state_columns].iloc[start].to_numpy(dtype = float)
        initial = [float(v) if np.isfinite(v) else None for v in initial]
        parameters["segments"].append({
            "start": str(data.index[start]),
            "end": str(data.index[stop - 1]), "n_hour": stop - start,
            "T_initial": initial[0] if len(initial) == 1 else initial,
        })
    parameters["schedule"]["electric_conversion"] = [f"kappa_{enduse}"]
    parameters["calibration"]["warmup_scope"] = (
        "Each continuous season segment"
    )
    parameters["validation"]["season_only"] = True
    if data.empty:
        parameters["status"] = "no_season"
    elif not (data[f"Q_{enduse}_max"] > 0).any():
        parameters["status"] = "no_electric_hvac"
    return parameters


# ----------------------------------------------------------------------- #
# restart only at season boundaries, never at holdout or month boundaries
def simulate_segments(model, data, parameters, simulate_rc, controlled = True):
    temperatures, loads = [], []
    start = 0
    for segment in parameters["segments"]:
        stop = start + segment["n_hour"]
        temperature, load = simulate_rc(
            model, data.iloc[start:stop], segment["T_initial"],
            parameters["enduse"], controlled
        )
        temperatures.append(temperature)
        loads.append(load)
        start = stop
    return np.concatenate(temperatures), np.concatenate(loads)


# ----------------------------------------------------------------------- #
# prepare one positive sensible load and its single-sided thermostat
def hvac_controls(data, enduse, controlled):
    sign = ENDUSE_SIGN[enduse]
    target = data[f"T_{enduse}"].fillna(-sign * np.inf).to_numpy()
    capacity = data[f"Q_{enduse}_max"].to_numpy()
    load = (
        np.zeros(len(data)) if controlled
        else data[f"Q_{enduse}_reference"].to_numpy().copy()
    )
    if (
        not np.isfinite(capacity).all() or np.any(capacity < 0)
        or not np.isfinite(load).all() or np.any(load < 0)
    ):
        raise ValueError("Invalid seasonal sensible capacity or load.")
    return target, capacity, load


# ----------------------------------------------------------------------- #
# use only adjacent calibration hours in the same continuous season segment
def calibration_transitions(data, periods):
    selected = periods["calibration"]
    segment = data["segment"].to_numpy()
    transitions = selected & np.roll(selected, 1)
    transitions &= segment == np.roll(segment, 1)
    transitions[:1] = False
    return transitions


# ----------------------------------------------------------------------- #
# normalize the calibration load with a capacity-based floor
def load_scale(data, periods, enduse):
    selected = periods["calibration"]
    reference = data.loc[selected, f"Q_{enduse}_reference"].to_numpy()
    return max(
        float(np.sqrt(np.mean(reference ** 2))) if len(reference) else 0.0,
        0.01 * float(data[f"Q_{enduse}_max"].max()), 1e-12
    )


# ----------------------------------------------------------------------- #
# share constrained calibration and diagnostics across the four topologies
def calibrate_parameters(
    parameters, rc_parameters, scale, lower, design, rhs, residual,
    n_transition, n_thermal = 0, jac = "3-point"
):
    values = np.ones(len(rc_parameters))
    parameters["status"] = "optimization_failed"
    try:
        if n_transition < 12:
            raise ValueError("Insufficient consecutive calibration hours.")
        seed = lsq_linear(design, rhs, bounds = (lower, np.inf))
        values = np.maximum(seed.x, lower + 1e-10)
        fit = least_squares(
            residual, values, bounds = (lower, np.inf),
            jac = jac, max_nfev = 200
        )
        values = fit.x
        rank = int(np.linalg.matrix_rank(fit.jac))
        hits = [
            rc_parameters[i] for i in range(n_thermal)
            if (
                fit.active_mask[i] < 0
                or np.isclose(fit.x[i], lower[i], rtol = 0.1, atol = 0)
            )
        ]
        parameters["calibration"].update({
            "solver_success": bool(fit.success), "message": str(fit.message),
            "nfev": int(fit.nfev), "jacobian_rank": rank,
            "normalized_cost": float(fit.cost),
        })
        if n_thermal:
            parameters["calibration"]["thermal_bound_hits"] = hits
        identified = rank == len(rc_parameters) and not hits
        parameters["status"] = "active" if identified else "unidentified"
        if not fit.success:
            parameters["status"] = "optimization_failed"
    except (
        ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError
    ) as error:
        parameters["calibration"].update({
            "solver_success": False, "message": str(error),
        })
    parameters.update({
        k: float(v) for k, v in zip(rc_parameters, values * scale)
    })
    parameters["battery"]["enabled"] = parameters["status"] == "active"
    return parameters


# ----------------------------------------------------------------------- #
# exact zero-order-hold discretization, including an open thermal branch
def discretize_rc(c, h):
    if (
        not np.isfinite(c) or c <= 0
        or not np.isfinite(h).all() or np.any(h < 0)
    ):
        raise ValueError(
            "RC capacity must be positive and conductance non-negative."
        )
    a = np.exp(-h / c)
    b = np.divide(
        -np.expm1(-h / c), h, out = np.full(len(h), 1 / c), where = h > 0
    )
    return a, b


# ----------------------------------------------------------------------- #
# apply the thermostat and advance the state without temperature resets
def simulate_rc(data, initial, a, b, forcing, enduse, controlled = True):
    sign = ENDUSE_SIGN[enduse]
    target, capacity, load = hvac_controls(data, enduse, controlled)
    temperature = np.empty(len(data))
    previous = initial
    for k in range(len(data)):
        free = a[k] * previous + b[k] * forcing[k]
        if controlled:
            load[k] = min(
                max(sign * (target[k] - free) / b[k], 0.0), capacity[k]
            )
        previous = free + sign * b[k] * load[k]
        temperature[k] = previous
    return temperature, load


# ----------------------------------------------------------------------- #
# advance one mass state and its algebraic air output (2R1C and 3R1C)
def simulate_mass_rc(
    parameters, data, initial, enduse, discretize_rc, controlled = True
):
    if not np.isscalar(initial) or not np.isfinite(initial):
        raise ValueError("Initial mass temperature must be a finite scalar.")
    a, b, c, d = discretize_rc(parameters, data)
    inputs = data[["T_out", "T_vent", "Q_internal", "Q_solar"]].to_numpy(
        dtype = float
    )
    fixed = data["Q_HVAC_fixed"].to_numpy()
    if not np.isfinite(inputs).all() or not np.isfinite(fixed).all():
        raise ValueError("RC inputs must be finite.")
    sign = ENDUSE_SIGN[enduse]
    target, capacity, load = hvac_controls(data, enduse, controlled)
    mass_forcing = np.sum(b[:, :4] * inputs, axis = 1) + b[:, 4] * fixed
    air_forcing = np.sum(d[:, :4] * inputs, axis = 1) + d[:, 4] * fixed
    response = c * b[:, 4] + d[:, 4]
    if not np.isfinite(response).all() or np.any(response <= 0):
        raise ValueError("RC model requires positive finite HVAC response.")
    temperature = np.empty((len(data), 2))
    previous = initial
    for k in range(len(data)):
        mass = a[k] * previous + mass_forcing[k]
        air = c[k] * mass + air_forcing[k]
        if controlled:
            load[k] = min(
                max(sign * (target[k] - air) / response[k], 0.0), capacity[k]
            )
        mass += sign * b[k, 4] * load[k]
        air += sign * response[k] * load[k]
        temperature[k, 0], temperature[k, 1] = air, mass
        previous = mass
    return temperature, load


# ----------------------------------------------------------------------- #
# initialize common parameters, units and validation metadata
def initialize_parameters(properties, periods, model, h_name, enduse):
    sign = "+" if enduse == "heat" else "-"
    parameters = {
        "model": model, "dt": 1.0,
        "state": (
            "Indoor temperature; each CSV row is one interval's end state"
        ),
        "C": None, h_name: None, "R" + h_name[1:]: None,
        "g_internal": None, "g_solar": None,
        "C_initial": properties["C"],
        h_name + "_initial": properties[h_name],
        "units": {
            "C": "MWh/K", "R": "K/MW", "H": "MW/K", "power": "MW",
            "energy": "MWh", "temperature": "degC", "time": "h",
            "gain": "1", "k_GRID": "MW_e/MW_th", "kappa": "MW_th/MW_e",
            "a": "1", "b": "K/MW",
        },
        "equation": None,
        "discretization": "Exact zero-order hold, dt = 1 h",
        "schedule": {
            "file": "recon.csv",
        },
        "battery": {
            "enabled": False,
            "coefficients": f"recon.csv: a, b, kappa_{enduse}",
            "temperature_equation": (
                "dT_end = a*dT_start "
                f"{sign} b*kappa_{enduse}*dP_{enduse}"
            ),
            "energy_state": (
                "x = C*(T-T_baseline), thermal MWh; multiply b by C"
            ),
            "bounds": (
                "Comfort and terminal-state bounds are not specified here"
            ),
        },
        "assumptions": [
            "Category extensive quantities already include "
            "inference weights.",
            "GRID_reference is hourly timeline MWh divided by dt = 1 h.",
            f"Q_{enduse}_reference/model are electrically supplied sensible MW.",
            "Q_HVAC_fixed is signed fixed sensible MW, including the "
            "opposite end use at baseline. Its electricity is in P_GRID_fixed.",
            "Latent loads, system losses, auxiliaries and other "
            "electricity are fixed.",
            "Baseline expert allocation and electric conversion are "
            "held fixed under the exported deviation equation.",
            "kappa is an electric-to-thermal conversion, not a battery "
            "efficiency.",
            "One equivalent thermostat approximates heterogeneous "
            "building controls; baseline validation does not validate "
            "changed-control responses.",
        ],
        "calibration": {
            "method": (
                "Constrained heat-balance seed, then joint trajectory "
                "least squares"
            ),
            "holdout": "Last seven days of each month",
            "warmup_hours": 168,
            "n_hour": int(periods["calibration"].sum()),
            "solver_success": None, "jacobian_rank": None,
        },
        "validation": {
            "metrics": "metric.csv", "scope": "Typical baseline only",
        },
    }
    return parameters


# ----------------------------------------------------------------------- #
# fit scaled positive thermal parameters and non-negative gains
def fit_surrogate_model(
    data, properties, periods, parameters, rc_parameters,
    fixed_transfer, simulate_rc
):
    h_name = rc_parameters[1]
    if "status" in parameters:
        return parameters
    if properties["C"] <= 0 or properties[h_name] <= 0:
        parameters["status"] = "no_thermal_model"
        return parameters

    enduse = parameters["enduse"]
    selected = periods["calibration"]
    transitions = calibration_transitions(data, periods)
    t = data["T_reference"].to_numpy()
    scale = np.array([properties["C"], properties[h_name], 1.0, 1.0])
    lower = np.array([1e-6, 1e-6, 0.0, 0.0])
    x = np.column_stack([
        t - np.roll(t, 1), -(data["T_out"] - t),
        -data["Q_internal"], -data["Q_solar"],
    ]) * scale
    rhs = (
        fixed_transfer + data["Q_HVAC_fixed"]
        + ENDUSE_SIGN[enduse] * data[f"Q_{enduse}_reference"]
    ).to_numpy()
    normalization = load_scale(data, periods, enduse)

    def residual(values):
        model = dict(zip(rc_parameters, values * scale))
        driven, _ = simulate_segments(
            model, data, parameters, simulate_rc, False
        )
        _, load = simulate_segments(model, data, parameters, simulate_rc)
        return np.concatenate([
            (driven - t)[selected],
            (load - data[f"Q_{enduse}_reference"].to_numpy())[selected]
            / normalization,
        ])

    calibrate_parameters(
        parameters, rc_parameters, scale, lower,
        x[transitions], rhs[transitions], residual,
        int(transitions.sum()), jac = "2-point"
    )
    parameters["R" + h_name[1:]] = 1 / parameters[h_name]
    return parameters


# ----------------------------------------------------------------------- #
# reconstruct electricity using a model's simulation and discretization
def reconstruct_surrogate(data, parameters, simulate_rc, discretize_rc):
    enduse = parameters["enduse"]
    result = initialize_reconstruction(data, enduse)
    if parameters["C"] is not None:
        temperature, load = simulate_segments(
            parameters, data, parameters, simulate_rc
        )
        result["T_model"] = temperature
        result[f"Q_{enduse}_model"] = load
        result["T_driven_model"] = simulate_segments(
            parameters, data, parameters, simulate_rc, False
        )[0]
        result["a"], result["b"] = discretize_rc(parameters, data)
    else:
        result[["T_model", "T_driven_model", "a", "b"]] = np.nan
        result[f"Q_{enduse}_model"] = (
            np.nan if parameters["status"] == "no_thermal_model" else 0.0
        )
    return finalize_reconstruction(result, enduse)


# ----------------------------------------------------------------------- #
# initialize shared electric conversion without changing the source loads
def initialize_reconstruction(data, enduse):
    result = data.copy()
    k = result[f"k_GRID_{enduse}"].to_numpy()
    result[f"kappa_{enduse}"] = np.divide(
        1.0, k, out = np.zeros(len(k)), where = k > 0
    )
    result[f"P_{enduse}_reference"] = k * result[f"Q_{enduse}_reference"]
    return result


# ----------------------------------------------------------------------- #
# add sensible electricity and errors for either state dimension
def finalize_reconstruction(result, enduse):
    result[f"P_{enduse}_model"] = (
        result[f"k_GRID_{enduse}"] * result[f"Q_{enduse}_model"]
    )
    result["GRID_model"] = result["P_GRID_fixed"] + result[f"P_{enduse}_model"]
    for name in ["GRID", f"Q_{enduse}", "T"]:
        result[name + "_error"] = (
            result[name + "_model"] - result[name + "_reference"]
        )
    return result
