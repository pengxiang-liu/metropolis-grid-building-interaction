# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""One dynamic mass temperature and algebraic indoor air temperature.

Three fitted conductances connect air/mass, air/outdoors and mass/outdoors.
Known hourly ventilation is merged into the air/outside branch. All powers
use MW, capacities MWh/K and temperatures degC. The air output includes an
instantaneous HVAC term, which must also enter downstream comfort bounds.
"""

import numpy as np

from . import model_common as common


RC_PARAMETERS = [
    "C_mass", "H_ma", "H_ao", "H_mo",
    "g_internal_air", "g_solar_air", "g_internal_mass", "g_solar_mass",
]
INPUT_ORDER = ["T_out", "T_vent", "Q_internal", "Q_solar", "Q_HVAC"]


# ----------------------------------------------------------------------- #
# exact mass-state transition and algebraic end-of-hour air output
def discretize_rc(parameters, data):
    """Return a(n), B(n,5), c(n), d(n,5), in INPUT_ORDER."""
    values = np.array(
        [parameters[k] for k in RC_PARAMETERS], dtype = float
    )
    vent = data["H_vent"].to_numpy(dtype = float)
    if (
        not np.isfinite(values).all() or values[0] <= 0
        or np.any(values[1:] < 0)
        or not np.isfinite(vent).all() or np.any(vent < 0)
    ):
        raise ValueError(
            "3R1C capacity must be positive; conductances/gains finite "
            "and non-negative."
        )
    cm, hm, hao, hmo, gai, gas, gmi, gms = values
    denominator = hm + hao + vent
    if np.any(denominator <= 0):
        raise ValueError("3R1C requires positive air-node conductance.")
    alpha = hm / denominator
    effective = hmo + alpha * (hao + vent)
    a, b = common.discretize_rc(cm, effective)
    mass_input = b[:, None] * np.column_stack([
        hmo + alpha * hao, alpha * vent, alpha * gai + gmi,
        alpha * gas + gms, alpha,
    ])
    air_input = np.column_stack([
        hao / denominator, vent / denominator, gai / denominator,
        gas / denominator, 1 / denominator,
    ])
    return a, mass_input, alpha, air_input


# ----------------------------------------------------------------------- #
# simulate mass and algebraic air output without reference resets
def simulate_rc(parameters, data, initial, enduse, controlled = True):
    return common.simulate_mass_rc(
        parameters, data, initial, enduse, discretize_rc, controlled
    )


# ----------------------------------------------------------------------- #
# identify one mass capacity, three conductances and four gain coefficients
def fit_surrogate_model(data, properties, periods, enduse, segments):
    if "T_mass_reference" not in data:
        raise ValueError(
            "3R1C requires T_mass_reference from the expert thermal data."
        )
    cm, h = float(properties["C"]), float(properties["H_envelope"])
    if not np.isfinite([cm, h]).all() or cm < 0 or h < 0:
        raise ValueError(
            "3R1C initial thermal properties must be finite and "
            "non-negative."
        )
    scale = np.array([cm, 5 * h, 0.2 * h, 0.8 * h, 1, 1, 1, 1])
    sign = "+" if enduse == "heat" else "-"
    parameters = {
        "model": "3R1C", "dt": 1.0,
        "state_order": ["T_mass"], "output_order": ["T_air", "T_mass"],
        "input_order": list(INPUT_ORDER),
        **dict.fromkeys(RC_PARAMETERS),
        "R_ma": None, "R_ao": None, "R_mo": None,
        "initial_parameters": dict(zip(RC_PARAMETERS, scale.tolist())),
        "units": {
            "C": "MWh/K", "R": "K/MW", "H": "MW/K", "power": "MW",
            "energy": "MWh", "temperature": "degC",
            "time": "h", "gain": "1",
            "k_GRID": "MW_e/MW_th", "kappa": "MW_th/MW_e", "a_mass": "1",
            "b_mass": "K/MW", "alpha_air": "1", "d_air": "K/MW",
        },
        "equation": {
            "air": (
                "0 = H_ma*(T_mass-T_air) + H_ao*(T_out-T_air) "
                "+ H_vent*(T_vent-T_air) + g_internal_air*Q_internal "
                "+ g_solar_air*Q_solar + Q_HVAC"
            ),
            "mass": (
                "C_mass*dT_mass/dt = H_ma*(T_air-T_mass) "
                "+ H_mo*(T_out-T_mass) "
                "+ g_internal_mass*Q_internal + g_solar_mass*Q_solar"
            ),
            "Q_HVAC": (
                f"Q_HVAC_fixed {sign} kappa_{enduse}*P_{enduse}"
            ),
        },
        "discretization": (
            "Exact hourly zero-order hold of the reduced mass balance; "
            "air is an algebraic end-of-hour output"
        ),
        "time_constant(h)": None,
        "schedule": {
            "file": "recon.csv", "ventilation": "H_vent",
            "air_outside_equivalent": (
                "H_ao+H_vent, with conductance-weighted T_out/T_vent"
            ),
        },
        "battery": {
            "enabled": False, "state_dimension": 1, "state": "T_mass",
            "state_equation": (
                "delta_T_mass_end = a_mass*delta_T_mass_start "
                "+ b_mass*delta_q"
            ),
            "air_equation": (
                "delta_T_air_end = alpha_air*delta_T_mass_end "
                "+ d_air*delta_q"
            ),
            "delta_q": f"{sign}kappa_{enduse}*delta_P_{enduse}",
            "energy_state": (
                "E = C_mass*delta_T_mass, thermal MWh; "
                "E_end = a_mass*E_start+C_mass*b_mass*delta_q"
            ),
            "coefficients": "recon.csv: a_mass, b_mass, alpha_air, d_air",
            "comfort_output": (
                "Comfort constraints must include the direct-power "
                "d_air term"
            ),
            "bounds": (
                "Comfort and terminal-state bounds are not specified here"
            ),
        },
        "assumptions": [
            "Category extensive quantities already include "
            "inference weights.",
            "GRID_reference is hourly timeline MWh divided by dt = 1 h.",
            f"Q_{enduse}_reference/model are electric sensible MW.",
            "Q_HVAC_fixed is signed fixed sensible MW, including the "
            "opposite end use at baseline. Its electricity is in P_GRID_fixed.",
            "Latent loads, system losses, auxiliaries and other "
            "electricity are fixed.",
            "Known hourly ventilation is merged into the air/outside "
            "branch; "
            "Q_vent must not be added again.",
            "Baseline expert allocation, ventilation and electric "
            "conversion remain fixed under the deviation equation; "
            "kappa is not a battery efficiency.",
            "One equivalent thermostat approximates heterogeneous "
            "building controls; baseline validation does not validate "
            "changed-control responses.",
        ],
        "calibration": {
            "method": (
                "Constrained air/mass heat-balance seed, then joint "
                "trajectory least squares"
            ),
            "holdout": "Last seven days of each month",
            "warmup_hours": 168,
            "n_hour": int(periods["calibration"].sum()),
            "solver_success": None,
            "jacobian_rank": None, "thermal_bound_hits": [],
            "thermal_bound_tolerance": (
                "Within 10% of the scaled 1e-6 lower bounds"
            ),
        },
        "validation": {
            "metrics": "metric.csv",
            "scope": (
                "Typical baseline only; "
                "uses CEA mass temperature and hourly ventilation"
            ),
        },
    }
    common.initialize_season(
        parameters, data, enduse, segments, ["T_mass_reference"]
    )
    if "status" in parameters:
        return parameters
    if cm <= 0 or h <= 0:
        parameters["status"] = "no_thermal_model"
        return parameters
    observed = data[["T_reference", "T_mass_reference"]].to_numpy(
        dtype = float
    )
    if not np.isfinite(observed).all():
        raise ValueError(
            "3R1C requires finite reference air and mass temperatures."
        )
    selected = periods["calibration"]
    transitions = common.calibration_transitions(data, periods)
    air, mass = observed.T
    zero = np.zeros(len(data))
    xa = np.column_stack([
        zero, mass - air, data["T_out"] - air, zero,
        data["Q_internal"], data["Q_solar"], zero, zero,
    ])
    xm = np.column_stack([
        mass - np.roll(mass, 1), -(air - mass),
        zero, -(data["T_out"] - mass),
        zero, zero, -data["Q_internal"], -data["Q_solar"],
    ])
    design = np.vstack([xa[selected], xm[transitions]]) * scale
    power = (
        data["Q_HVAC_fixed"]
        + common.ENDUSE_SIGN[enduse] * data[f"Q_{enduse}_reference"]
    ).to_numpy()
    rhs = np.r_[
        (
            -data["H_vent"] * (data["T_vent"] - air) - power
        ).to_numpy()[selected],
        zero[transitions]
    ]
    lower = np.array([1e-6] * 4 + [0.0] * 4)
    normalization = common.load_scale(data, periods, enduse)

    def residual(vector):
        model = dict(zip(RC_PARAMETERS, vector * scale))
        driven, _ = common.simulate_segments(
            model, data, parameters, simulate_rc, False
        )
        _, load = common.simulate_segments(model, data, parameters, simulate_rc)
        return np.concatenate([
            (driven[:, 0] - air)[selected],
            (driven[:, 1] - mass)[selected],
            (load - data[f"Q_{enduse}_reference"].to_numpy())[selected]
            / normalization,
        ])

    common.calibrate_parameters(
        parameters, RC_PARAMETERS, scale, lower, design, rhs, residual,
        int(transitions.sum()), n_thermal = 4
    )
    for branch in ["ma", "ao", "mo"]:
        parameters[f"R_{branch}"] = 1 / parameters[f"H_{branch}"]
    denominator = (
        parameters["H_ma"] + parameters["H_ao"] + data["H_vent"].to_numpy()
    )
    effective = parameters["H_mo"] + parameters["H_ma"] * (
        parameters["H_ao"] + data["H_vent"].to_numpy()
    ) / denominator
    tau = parameters["C_mass"] / effective
    parameters["time_constant(h)"] = {
        "min": float(tau.min()),
        "median": float(np.median(tau)),
        "max": float(tau.max()),
    }
    return parameters


# ----------------------------------------------------------------------- #
# reconstruct temperatures and export the mass-state/air-output map
def reconstruct_surrogate(data, parameters):
    enduse = parameters["enduse"]
    result = common.initialize_reconstruction(data, enduse)
    if parameters["C_mass"] is not None:
        temperature, load = common.simulate_segments(
            parameters, data, parameters, simulate_rc
        )
        driven = common.simulate_segments(
            parameters, data, parameters, simulate_rc, False
        )[0]
        result["T_model"], result["T_mass_model"] = (
            temperature[:, 0], temperature[:, 1]
        )
        result["T_driven_model"], result["T_mass_driven_model"] = (
            driven[:, 0], driven[:, 1]
        )
        result[f"Q_{enduse}_model"] = load
        a, b, c, d = discretize_rc(parameters, data)
        result["a_mass"], result["b_mass"] = a, b[:, 4]
        result["alpha_air"], result["d_air"] = c, d[:, 4]
    else:
        result[[
            "T_model", "T_mass_model",
            "T_driven_model", "T_mass_driven_model",
            "a_mass", "b_mass", "alpha_air", "d_air"
        ]] = np.nan
        result[f"Q_{enduse}_model"] = (
            np.nan if parameters["status"] == "no_thermal_model" else 0.0
        )
    result = common.finalize_reconstruction(result, enduse)
    result["T_mass_error"] = (
        result["T_mass_model"] - result["T_mass_reference"]
    )
    return result
