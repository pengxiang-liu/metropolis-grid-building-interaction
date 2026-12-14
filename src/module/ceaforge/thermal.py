# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
Export CEA RC parameters and hourly heat balances during demand simulation.
"""

import os
import json
import numpy as np
import pandas as pd


# ----------------------------------------------------------------------- #
# export the CEA objects already calculated by demand
def export_thermal(bpr, building_name, date, locator, tsd):
    from cea.demand import rc_model_SIA as rc

    prop = bpr.rc_model
    fp_dmp = os.path.join(locator.scenario, "outputs", "data", "thermal",
                          building_name)
    os.makedirs(fp_dmp, exist_ok = True)
    parameters = {
        "C": float(prop.Cm / 3.6e9), "Af": float(prop.Af),
        "H_envelope": float((prop.Htr_op + prop.Htr_w) / 1e6),
        "Q_heat_max": float(bpr.hvac["Qhsmax_Wm2"] * prop.Af / 1e6)
                      if bpr.hvac["class_hs"] != "NONE" else 0.0,
        "Q_cool_max": float(bpr.hvac["Qcsmax_Wm2"] * prop.Af / 1e6)
                      if bpr.hvac["class_cs"] != "NONE" else 0.0,
        "units": {"C": "MWh/K", "Af": "m2", "H_envelope": "MW/K",
                  "power": "MW", "temperature": "degC", "time": "h"},
    }
    with open(os.path.join(fp_dmp, "parameters.json"), "w") as f:
        json.dump(parameters, f, indent = 4)

    temperature = tsd.rc_model_temperatures
    vent = tsd.ventilation_mass_flows
    outdoor = tsd.weather.T_ext
    total = vent.m_ve_mech + vent.m_ve_window + vent.m_ve_inf
    supply = np.divide(
        vent.m_ve_mech * np.nan_to_num(temperature.theta_ve_mech)
        + (vent.m_ve_window + vent.m_ve_inf) * outdoor,
        total, out = np.array(outdoor, dtype = float), where = total > 0,
    )
    conductance = np.nan_to_num(rc.calc_h_ea(
        vent.m_ve_mech, vent.m_ve_window, vent.m_ve_inf
    )) / 1e6
    fraction = min(prop.Af / prop.Aef, 1.0) if prop.Aef > 0 else 0.0
    internal = (
        rc.calc_phi_i_l(tsd.electrical_loads.El * fraction)
        + rc.calc_phi_i_a(
            tsd.electrical_loads.Ea * fraction, tsd.electrical_loads.Epro
        )
        + rc.calc_phi_i_p(tsd.occupancy.Qs)
    ) / 1e6
    solar = np.nan_to_num(tsd.solar.I_sol_and_I_rad) * prop.Hs_ag / 1e6
    if np.isclose(prop.Af, 0):
        internal = np.zeros(len(date))
    df = pd.DataFrame({
        "date": date, "T_out": outdoor,
        "T_reference": np.where(
            np.isfinite(temperature.T_int), temperature.T_int, outdoor
        ),
        "T_mass": temperature.theta_m,
        "T_heat": temperature.ta_hs_set, "T_cool": temperature.ta_cs_set,
        "Q_internal": internal,
        "Q_solar": solar,
        "H_vent": conductance, "T_vent": supply,
        "Q_vent": conductance * (supply - outdoor),
    })
    for enduse, loads, prefix in [
        ("heat", tsd.heating_loads, "Qhs"),
        ("cool", tsd.cooling_loads, "Qcs"),
    ]:
        for suffix, field in [("", "sen_rc"), ("_sys", "sys"),
                              ("_latent", "lat_sys")]:
            df[f"Q_{enduse}{suffix}"] = np.abs(
                np.nan_to_num(getattr(loads, f"{prefix}_{field}"))
            ) / 1e6
        df[f"Q_{enduse}_loss"] = np.abs(np.nan_to_num(
            getattr(loads, prefix + "_em_ls")
            + getattr(loads, prefix + "_dis_ls")
        )) / 1e6
        df[f"Q_{enduse}_max"] = (
            parameters[f"Q_{enduse}_max"]
            * np.isfinite(df[f"T_{enduse}"])
        )
    df.to_csv(os.path.join(fp_dmp, "hourly.csv"), index = False)


# ----------------------------------------------------------------------- #
# install the export only in the requesting CEA process
def install_thermal_export():
    from cea.demand import thermal_loads

    original = thermal_loads.write_results

    def write_results(
        bpr, building_name, date, locator, tsd, debug, config
    ):
        result = original(
            bpr, building_name, date, locator, tsd, debug, config
        )
        export_thermal(bpr, building_name, date, locator, tsd)
        return result

    thermal_loads.write_results = write_results
