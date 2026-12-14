# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
Run the CEA CLI with optional system loss correction and thermal exports.
"""

import os
import math
import sys
from dataclasses import replace
from functools import partial

import numpy as np

# Explicit paths also support Python's isolated mode (-I).
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from correction import correct_system_losses
from cea.demand import (
    airconditioning_model, electrical_loads, sensible_loads, space_emission_systems
)


# ----------------------------------------------------------------------- #
# guard emission temperatures when heating is off for the entire year
def _guard_inactive_heating(original, bpr, tsd):
    """Reuse inactive heating outputs without changing the building settings."""
    setpoints = tsd.rc_model_temperatures.ta_hs_set
    loads = tsd.heating_loads.Qhs_sys
    if (
        bpr.hvac["class_hs"] in ("RADIATOR", "FLOOR_HEATING")
        and setpoints.size == loads.size > 0
        and np.isnan(setpoints).all()
        and np.isfinite(loads).all()
        and (loads == 0.0).all()
    ):
        # This local copy affects only emission temperatures, including flow.
        bpr = replace(bpr, hvac = {**bpr.hvac, "class_hs": "NONE"})
    return original(bpr, tsd)


# ----------------------------------------------------------------------- #
# guard recirculation airflow for unloaded or moisture-limited cooling
def _guard_cooling_airflow(
    original, qc_sen_demand_aru, g_dhu_demand_aru, t_int_prev, x_int_prev,
    bpr, t_control, x_control
):
    """Size humidity-driven airflow from CEA's extractable moisture limit.

    Apply the existing moisture limit before airflow sizing so a vanishing
    humidity difference cannot produce unbounded sensible cooling.
    """
    t_sup_c_aru = bpr.hvac["Tc_sup_air_aru_C"]
    if (
        t_control and not x_control and qc_sen_demand_aru == 0.0
        and all(
            math.isfinite(v) for v in (t_int_prev, x_int_prev, t_sup_c_aru)
        )
    ):
        return {
            "qc_sen_aru": 0.0, "qc_lat_aru": 0.0, "g_dhu_aru": 0.0,
            "ma_sup_cs_aru": 0.0, "ta_sup_cs_aru": t_sup_c_aru,
            "ta_re_cs_aru": t_int_prev,
        }
    if x_control:
        x_coil = airconditioning_model.convert_rh_to_moisture_content(
            100.0, bpr.hvac["Tscs0_aru_C"]
        )
        moisture_limit = max((
            airconditioning_model.total_moisture_in_zone(bpr, x_int_prev)
            - airconditioning_model.total_moisture_in_zone(bpr, x_coil)
        ) / 3600.0, 0.0)
        if all(math.isfinite(v) for v in (
            qc_sen_demand_aru, g_dhu_demand_aru, t_int_prev, x_int_prev,
            t_sup_c_aru, x_coil, moisture_limit
        )):
            if x_int_prev > x_coil:
                g_dhu_demand_aru = min(g_dhu_demand_aru, moisture_limit)
            else:
                # The coil cannot remove moisture. Preserve sensible cooling
                # without entering CEA's zero humidity-difference division.
                airflow = 0.0
                if t_control and qc_sen_demand_aru < 0 and t_sup_c_aru < t_int_prev:
                    airflow = qc_sen_demand_aru / (
                        airconditioning_model.C_A * (t_sup_c_aru - t_int_prev)
                    )
                return {
                    "qc_sen_aru": airflow * airconditioning_model.C_A
                                  * (t_sup_c_aru - t_int_prev),
                    "qc_lat_aru": 0.0, "g_dhu_aru": 0.0,
                    "ma_sup_cs_aru": airflow, "ta_sup_cs_aru": t_sup_c_aru,
                    "ta_re_cs_aru": t_int_prev,
                }
    return original(
        qc_sen_demand_aru, g_dhu_demand_aru, t_int_prev, x_int_prev,
        bpr, t_control, x_control
    )


# ----------------------------------------------------------------------- #
# guard cooling pump electricity for the zero-return sentinel
def _guard_cooling_pump(original, Qcs_sys, Qcs_sys0, deltaP_kPa, b, ts, tr):
    """Omit only pump electricity for CEA's active-cooling zero-return sentinel.
    Thermal loads and hydraulic outputs are unchanged by this approximation.
    """
    if (
        Qcs_sys < 0 and tr == 0.0 and ts > 0 and deltaP_kPa > 0
        and all(math.isfinite(v) for v in (Qcs_sys, ts, deltaP_kPa))
    ):
        print(
            "ceaforge cooling pump fallback: Eaux_cs=0 W; "
            f"load={Qcs_sys:.6g} W, water={ts:g}/{tr:g} C, "
            f"pressure={deltaP_kPa:g} kPa", flush = True
        )
        return 0.0
    return original(Qcs_sys, Qcs_sys0, deltaP_kPa, b, ts, tr)


# ----------------------------------------------------------------------- #
# install runtime hooks
def _install_runtime_hooks():
    """Install CEA hooks and return the loss correction settings."""
    correct_losses = os.environ.get("CEAFORGE_CORRECT_LOSSES", "1") == "1"
    max_loss_ratio = float(os.environ.get("CEAFORGE_MAX_LOSS_RATIO", "0.2"))
    if not math.isfinite(max_loss_ratio) or max_loss_ratio <= 0:
        raise ValueError("max_loss_ratio must be finite and positive.")
    if correct_losses:
        if not callable(getattr(space_emission_systems, "calc_q_em_ls", None)):
            raise RuntimeError(
                "CEA does not expose the expected calc_q_em_ls function."
            )
        space_emission_systems.calc_q_em_ls = partial(
            correct_system_losses, max_loss_ratio = max_loss_ratio
        )

    sensible_loads.calc_temperatures_emission_systems = partial(
        _guard_inactive_heating, sensible_loads.calc_temperatures_emission_systems
    )
    airconditioning_model.local_air_recirculation_unit_cooling = partial(
        _guard_cooling_airflow,
        airconditioning_model.local_air_recirculation_unit_cooling
    )
    electrical_loads.calc_Eauxf_cs_dis = partial(
        _guard_cooling_pump, electrical_loads.calc_Eauxf_cs_dis
    )

    if os.environ.get("CEAFORGE_EXPORT_THERMAL", "0") == "1":
        from thermal import install_thermal_export

        install_thermal_export()

    return correct_losses, max_loss_ratio


# ----------------------------------------------------------------------- #
# install hooks outside the main guard for spawn workers.
correct_losses, max_loss_ratio = _install_runtime_hooks()
# run the CEA CLI
if __name__ == "__main__":
    from cea.interfaces.cli.cli import main

    if correct_losses:
        print(
            f"ceaforge system loss correction: max_loss_ratio={max_loss_ratio}",
            flush = True
        )
    main()
