# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""Two-state RC model: outdoors -- effective building mass -- indoor air.

Envelope transfer enters the mass node; known hourly ventilation enters air.
Sensible HVAC heat enters the air node. Internal and solar gains may enter
both nodes. All hourly powers use MW and capacities use MWh/K.
Fits from the former outdoors--air--mass topology must be recalibrated.
"""

import numpy as np

from scipy.linalg import expm
from . import model_common as common


RC_PARAMETERS = [
    "C_air", "C_mass", "H_envelope", "H_am",
    "g_internal_air", "g_solar_air", "g_internal_mass", "g_solar_mass",
]
STATE_ORDER = ["T_air", "T_mass"]
INPUT_ORDER = ["T_out", "T_vent", "Q_internal", "Q_solar", "Q_HVAC"]
A_COLUMNS = [["a_aa", "a_am"], ["a_ma", "a_mm"]]
B_COLUMNS = [
    [
        f"b_{node}_{name}"
        for name in ["out", "vent", "internal", "solar", "hvac"]
    ]
    for node in ["a", "m"]
]


# ----------------------------------------------------------------------- #
# continuous state and input matrices, including isolated-node limits
def continuous_rc(parameters, data):
    values = np.array(
        [parameters[k] for k in RC_PARAMETERS], dtype = float
    )
    if (
        not np.isfinite(values).all() or np.any(values[:2] <= 0)
        or np.any(values[2:] < 0)
    ):
        raise ValueError(
            "2R2C capacities must be positive; conductances/gains "
            "non-negative."
        )
    ca, cm, he, hm, gai, gas, gmi, gms = values
    vent = data["H_vent"].to_numpy(dtype = float)
    if not np.isfinite(vent).all() or np.any(vent < 0):
        raise ValueError("2R2C H_vent must be finite and non-negative.")
    a, b = np.zeros((len(data), 2, 2)), np.zeros((len(data), 2, 5))
    a[:, 0, 0], a[:, 0, 1] = -(vent + hm) / ca, hm / ca
    a[:, 1, 0], a[:, 1, 1] = hm / cm, -(he + hm) / cm
    b[:, 0, :] = np.column_stack([
        np.zeros(len(data)), vent / ca,
        np.full((len(data), 3), [gai / ca, gas / ca, 1 / ca])
    ])
    b[:, 1, 0] = he / cm
    b[:, 1, 2], b[:, 1, 3] = gmi / cm, gms / cm
    return a, b


# ----------------------------------------------------------------------- #
# positive decay rates without cancellation in the slow eigenvalue
def decay_rates(parameters, data, a):
    alpha, delta = -a[:, 0, 0], -a[:, 1, 1]
    fast = 0.5 * (
        alpha + delta
        + np.hypot(
            alpha - delta, 2 * np.sqrt(a[:, 0, 1] * a[:, 1, 0])
        )
    )
    ca, cm = parameters["C_air"], parameters["C_mass"]
    he, hm = parameters["H_envelope"], parameters["H_am"]
    # Expand the determinant into non-negative terms to avoid subtracting
    # the air/mass coupling product from nearly equal diagonal products.
    determinant = (
        data["H_vent"].to_numpy() / ca * ((he + hm) / cm)
        + hm / ca * (he / cm)
    )
    slow = np.divide(
        determinant, fast, out = np.zeros(len(data)), where = fast > 0
    )
    return fast, slow


# ----------------------------------------------------------------------- #
# exact hourly zero-order hold with two decay modes and open branches
def discretize_rc(parameters, data):
    a, b = continuous_rc(parameters, data)
    fast, slow = decay_rates(parameters, data, a)
    gap = fast - slow
    alpha, delta = -a[:, 0, 0], -a[:, 1, 1]
    # Rationalized projector diagonals retain the small fast-node
    # capacity limit.
    larger = np.maximum(alpha, delta) - slow
    fraction = np.divide(
        a[:, 0, 1] * a[:, 1, 0], larger,
        out = np.zeros(len(data)), where = larger > 0
    )
    p00 = np.where(alpha >= delta, fraction, larger)
    p11 = np.where(alpha >= delta, larger, fraction)
    projector = np.empty_like(a)
    projector[:, 0, 0], projector[:, 1, 1] = p00, p11
    projector[:, 0, 1], projector[:, 1, 0] = a[:, 0, 1], a[:, 1, 0]
    np.divide(
        projector, gap[:, None, None], out = projector,
        where = gap[:, None, None] > 0
    )
    identity = np.eye(2)[None, :, :]
    es, ef = np.exp(-slow), np.exp(-fast)
    ad = (
        ef[:, None, None] * identity
        + (es * -np.expm1(-gap))[:, None, None] * projector
    )
    phi_fast = np.divide(
        -np.expm1(-fast), fast, out = np.ones(len(data)), where = fast > 0
    )
    phi_slow = np.divide(
        -np.expm1(-slow), slow, out = np.ones(len(data)), where = slow > 0
    )
    integral = (
        phi_fast[:, None, None] * identity
        + (phi_slow - phi_fast)[:, None, None] * projector
    )
    # A repeated mode is rare; the augmented exponential also covers
    # uncoupled nodes.
    for k in np.flatnonzero((gap == 0) & (fast > 0)):
        matrix = np.zeros((4, 4))
        matrix[:2, :2], matrix[:2, 2:] = a[k], np.eye(2)
        discrete = expm(matrix)
        ad[k], integral[k] = discrete[:2, :2], discrete[:2, 2:]
    return ad, integral @ b


# ----------------------------------------------------------------------- #
# advance both states with either a thermostat or known sensible HVAC input
def simulate_rc(parameters, data, initial, enduse, controlled = True):
    initial = np.asarray(initial, dtype = float)
    if initial.shape != (2,) or not np.isfinite(initial).all():
        raise ValueError(
            "2R2C initial state must contain finite air and mass "
            "temperatures."
        )
    a, b = discretize_rc(parameters, data)
    forcing = np.einsum(
        "nij,nj->ni", b[:, :, :4], data[INPUT_ORDER[:4]].to_numpy()
    )
    fixed = data["Q_HVAC_fixed"].to_numpy()
    sign = common.ENDUSE_SIGN[enduse]
    target, capacity, load = common.hvac_controls(data, enduse, controlled)
    forcing = forcing + fixed[:, None] * b[:, :, 4]
    a00, a01, a10, a11 = a[:, 0, 0], a[:, 0, 1], a[:, 1, 0], a[:, 1, 1]
    b_air, b_mass = b[:, 0, 4], b[:, 1, 4]
    if not np.isfinite(b_air).all() or np.any(b_air <= 0):
        raise ValueError(
            "2R2C has no finite positive hourly HVAC response."
        )
    temperature = np.empty((len(data), 2))
    air, mass = initial
    for k in range(len(data)):
        free_air = a00[k] * air + a01[k] * mass + forcing[k, 0]
        free_mass = a10[k] * air + a11[k] * mass + forcing[k, 1]
        if controlled:
            load[k] = min(
                max(sign * (target[k] - free_air) / b_air[k], 0.0), capacity[k]
            )
        power = sign * load[k]
        air, mass = (
            free_air + b_air[k] * power, free_mass + b_mass[k] * power
        )
        temperature[k, 0], temperature[k, 1] = air, mass
    return temperature, load


# ----------------------------------------------------------------------- #
# identify two capacities/conductances and non-negative gain allocation
def fit_surrogate_model(data, properties, periods, enduse, segments):
    if "T_mass_reference" not in data:
        raise ValueError(
            "2R2C requires T_mass_reference from the expert thermal data."
        )
    h = properties["H_envelope"]
    scale = np.array([
        0.05 * properties["C"], properties["C"], h, 5 * h, 1, 1, 1, 1
    ])
    sign = "+" if enduse == "heat" else "-"
    parameters = {
        "model": "2R2C", "topology": "outdoors--mass--air", "dt": 1.0,
        "state_order": list(STATE_ORDER), "input_order": list(INPUT_ORDER),
        **dict.fromkeys(RC_PARAMETERS), "R_envelope": None, "R_am": None,
        "initial_parameters": dict(zip(RC_PARAMETERS, scale.tolist())),
        "units": {
            "C": "MWh/K", "R": "K/MW", "H": "MW/K", "power": "MW",
            "energy": "MWh", "temperature": "degC",
            "time": "h", "gain": "1",
            "k_GRID": "MW_e/MW_th", "kappa": "MW_th/MW_e", "A": "1",
            "B_temperature": "1", "B_heat": "K/MW",
        },
        "equation": {
            "air": (
                "C_air*dT_air/dt = H_vent*(T_vent-T_air) "
                "+ H_am*(T_mass-T_air) "
                "+ g_internal_air*Q_internal "
                "+ g_solar_air*Q_solar + Q_HVAC"
            ),
            "mass": (
                "C_mass*dT_mass/dt = H_envelope*(T_out-T_mass) "
                "+ H_am*(T_air-T_mass) "
                "+ g_internal_mass*Q_internal + g_solar_mass*Q_solar"
            ),
            "Q_HVAC": (
                f"Q_HVAC_fixed {sign} kappa_{enduse}*P_{enduse}"
            ),
        },
        "discretization": (
            "Exact zero-order hold by two-mode matrix exponential, "
            "dt = 1 h; each CSV row is one interval's end state"
        ),
        "A": None, "B": None, "time_constants(h)": None,
        "schedule": {
            "file": "recon.csv", "ventilation": ["H_vent", "T_vent"],
        },
        "battery": {
            "enabled": False, "state_dimension": 2,
            "equation": (
                "delta_x_end = A*delta_x_start "
                f"{sign} B_thermal*kappa_{enduse}*delta_P_{enduse}"
            ),
            "B_thermal": None, "energy_weights": None,
            "energy_state": (
                "E = C_air*delta_T_air+C_mass*delta_T_mass, thermal MWh; "
                "E alone is not a closed scalar state"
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
            "H_envelope connects outdoors to mass and excludes "
            "ventilation; hourly H_vent and T_vent enter the air node.",
            "Baseline expert allocation, ventilation, supply temperature "
            "and electric conversion remain fixed "
            "under the deviation equation; kappa is not a battery "
            "efficiency.",
            "One equivalent thermostat approximates heterogeneous "
            "building controls; baseline validation does not validate "
            "changed-control responses.",
        ],
        "calibration": {
            "method": (
                "Constrained two-node heat-balance seed, then joint "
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
                "CEA mass temperature is an additional calibration target"
            ),
        },
    }
    common.initialize_season(
        parameters, data, enduse, segments, ["T_reference", "T_mass_reference"]
    )
    if "status" in parameters:
        return parameters
    if properties["C"] <= 0 or h <= 0:
        parameters["status"] = "no_thermal_model"
        return parameters
    observed = data[["T_reference", "T_mass_reference"]].to_numpy(
        dtype = float
    )
    if not np.isfinite(observed).all():
        raise ValueError(
            "2R2C requires finite reference air and mass temperatures."
        )
    selected = periods["calibration"]
    transitions = common.calibration_transitions(data, periods)
    air, mass = observed.T
    zero = np.zeros(len(data))
    xa = np.column_stack([
        air - np.roll(air, 1), zero, zero, -(mass - air),
        -data["Q_internal"], -data["Q_solar"], zero, zero,
    ])
    xm = np.column_stack([
        zero, mass - np.roll(mass, 1), -(data["T_out"] - mass), -(air - mass),
        zero, zero, -data["Q_internal"], -data["Q_solar"],
    ])
    design = np.vstack([xa[transitions], xm[transitions]]) * scale
    power = (
        data["Q_HVAC_fixed"]
        + common.ENDUSE_SIGN[enduse] * data[f"Q_{enduse}_reference"]
    ).to_numpy()
    ventilation = (data["H_vent"] * (data["T_vent"] - air)).to_numpy()
    rhs = np.r_[(power + ventilation)[transitions], zero[transitions]]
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
    parameters["R_envelope"], parameters["R_am"] = (
        1 / parameters["H_envelope"], 1 / parameters["H_am"]
    )
    parameters["A"] = {"file": "recon.csv", "columns": A_COLUMNS}
    parameters["B"] = {"file": "recon.csv", "columns": B_COLUMNS}
    rates = decay_rates(
        parameters, data, continuous_rc(parameters, data)[0]
    )
    parameters["time_constants(h)"] = {
        name: {
            "min": float(np.min(1 / rate)),
            "median": float(np.median(1 / rate)),
            "max": float(np.max(1 / rate)),
        }
        for name, rate in zip(["fast", "slow"], rates)
    }
    parameters["calibration"]["fast_time_constant_below_dt_hours"] = int(
        np.sum(1 / rates[0] < parameters["dt"])
    )
    parameters["battery"].update({
        "enabled": parameters["status"] == "active",
        "B_thermal": {
            "file": "recon.csv", "columns": [row[4] for row in B_COLUMNS],
        },
        "energy_weights": [parameters["C_air"], parameters["C_mass"]],
    })
    return parameters


# ----------------------------------------------------------------------- #
# reconstruct electricity and controlled/known-input state trajectories
def reconstruct_surrogate(data, parameters):
    enduse = parameters["enduse"]
    result = common.initialize_reconstruction(data, enduse)
    if parameters["C_air"] is not None:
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
        a, b = discretize_rc(parameters, data)
        for columns, values in [(A_COLUMNS, a), (B_COLUMNS, b)]:
            for i, row in enumerate(columns):
                for j, column in enumerate(row):
                    result[column] = values[:, i, j]
    else:
        result[[
            "T_model", "T_mass_model",
            "T_driven_model", "T_mass_driven_model"
        ]] = np.nan
        result[[
            column for row in A_COLUMNS + B_COLUMNS for column in row
        ]] = np.nan
        result[f"Q_{enduse}_model"] = (
            np.nan if parameters["status"] == "no_thermal_model" else 0.0
        )
    result = common.finalize_reconstruction(result, enduse)
    result["T_mass_error"] = (
        result["T_mass_model"] - result["T_mass_reference"]
    )
    return result
