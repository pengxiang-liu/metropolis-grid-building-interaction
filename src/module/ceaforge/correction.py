# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
Correct runtime losses, omitted services and EV-free CEA4 energy/emissions.
Write corrected building and analysis CSVs to the correction folder.
"""

import os
import math
import json
import yaml
import glob
import csv
import tempfile
import pandas as pd


LOADS = {
    "Qhpro_sys_kWh": "hot_water",
    "Qcpro_sys_kWh": "space_cooling",
    "Qcre_sys_kWh": "space_cooling",
    "Qcdata_sys_kWh": "space_cooling",
}
BASE_LOADS = ["Qhs_sys_kWh", "Qww_sys_kWh", "Qcs_sys_kWh", "E_sys_kWh"]
ZERO_EMISSION_CARRIERS = {"DH", "DC", "NONE", "SOLAR"}
# CEA exports energy to three decimals and emissions to two decimals.
ENERGY_ROUNDING = 0.000501
EMISSION_ROUNDING = 0.005001


# ----------------------------------------------------------------------- #
# correct heating and cooling emission/control losses during demand
def correct_system_losses(
    q_em_out, delta_theta_int_inc, theta_int_inc, theta_e_comb, q_em_max,
    max_loss_ratio = 0.2
):
    """Return signed losses bounded by load ratio and remaining capacity.

    Keep CEA's temperature-loss formula, rejecting opposite-sign losses
    before capping. The ratio limit is an engineering stabilization, not
    a standard value; distribution losses are calculated downstream.

    Args:
    - q_em_out (float): Sensible load in W; heating positive, cooling negative.
    - delta_theta_int_inc (float): Emission/control temperature correction in K.
    - theta_int_inc (float): Corrected indoor temperature in degrees C.
    - theta_e_comb (float): Equivalent outdoor temperature in degrees C.
    - q_em_max (float): Signed heating/cooling system capacity in W.
    - max_loss_ratio (float): Finite positive loss/load limit; defaults to 0.2.
    """
    if not math.isfinite(max_loss_ratio) or max_loss_ratio <= 0:
        raise ValueError("max_loss_ratio must be finite and positive.")
    difference = theta_int_inc - theta_e_comb
    if q_em_out == 0 or abs(difference) < 1e-6:
        return 0.0
    loss = q_em_out * (delta_theta_int_inc / difference)
    if loss * q_em_out <= 0:
        return 0.0
    remaining = max(0.0, abs(q_em_max) - abs(q_em_out))
    return math.copysign(
        min(abs(loss), max_loss_ratio * abs(q_em_out), remaining), q_em_out
    )


# ----------------------------------------------------------------------- #
# correct building, hourly and annual final energy
def correct_final_energy(workspace, what_if_name = None):
    """Supplement omitted services and remove EV charging from energy CSVs.
    Read original results on every call; only correction outputs are replaced.
    Return the absolute correction/corr_final_energy.csv path.

    Args:
    - workspace (str or os.PathLike): Scenario directory with CEA4 demand
      and final-energy results.
    - what_if_name (str or None): Analysis name; None uses the scenario name.
    """
    analysis, buildings, towers = correction_inputs(workspace, what_if_name)
    folder = os.path.join(analysis, "final-energy")
    result, dates = read_hourly(os.path.join(folder, "final_energy.csv"))
    summary = _read_summary(
        os.path.join(folder, "final_energy_buildings.csv"), buildings
    )
    for building, increments, ev in _supplemental_energy(
        workspace, buildings, towers, dates
    ):
        hourly, _ = read_hourly(
            os.path.join(folder, building + ".csv"), dates
        )
        for col in ["E_sys_kWh", "E_sys_GRID_kWh"]:
            hourly[col] = _subtract_ev(hourly[col], ev, f"{building}/{col}")
        for col in ["E_sys_kWh", "GRID_kWh"]:
            result[col] = _subtract_ev(
                result[col], ev, col, len(buildings) * ENERGY_ROUNDING
            )
        annual_cols = ["E_sys_MWh", "GRID_MWh"]
        summary.loc[building, annual_cols] = _subtract_ev(
            summary.loc[building, annual_cols], ev.sum() / 1000.0,
            f"{building}/annual electricity"
        )
        for (col, carrier), energy in increments.items():
            _add_column(hourly, col[:-4] + "_" + carrier + "_kWh", energy)
            _add_column(result, carrier + "_kWh", energy)
            annual_col = carrier + "_MWh"
            if annual_col not in summary:
                summary[annual_col] = 0.0
            summary.at[building, annual_col] += energy.sum() / 1000.0
        # Keep CEA's peak definition: useful heating, hot water, cooling
        # and end-use electricity, with EV charging removed from the latter.
        peak = hourly[BASE_LOADS].sum(axis = 1).idxmax()
        summary.at[building, "peak_demand_kW"] = hourly.loc[peak, BASE_LOADS].sum()
        summary.at[building, "peak_datetime"] = hourly.at[peak, "date"]
        _write_corrected(hourly, analysis, building + ".csv")

    carriers = carrier_columns(result)
    if not carriers:
        raise ValueError("Missing final-energy carrier columns.")
    result["TOTAL_kWh"] = result[carriers].sum(axis = 1)
    summary["TOTAL_MWh"] = summary[carrier_columns(summary, "MWh")].sum(axis = 1)
    _write_corrected(summary.reset_index(), analysis, "final_energy_buildings.csv")
    return _write_corrected(result, analysis, "final_energy.csv")


# ----------------------------------------------------------------------- #
# correct hourly and lifetime emissions
def correct_emissions(workspace, what_if_name = None):
    """Supplement omitted services and remove EV charging emissions.

    Repeat annual increments over each building's active timeline years.
    Use database factors without grid overrides or decarbonisation, retaining
    other original emissions and solar offsets. Always read original results;
    return the absolute corrected hourly CSV path.

    Args:
    - workspace (str or os.PathLike): Scenario directory with CEA4 demand
      and emissions results, including per-building timelines.
    - what_if_name (str or None): Analysis name; None uses the scenario name.
    """
    analysis, buildings, towers = correction_inputs(workspace, what_if_name)
    folder = os.path.join(analysis, "emissions")
    result, dates = read_hourly(os.path.join(folder, "emissions_operational.csv"))
    summary = _read_summary(
        os.path.join(folder, "emissions_buildings.csv"), buildings
    )
    timeline = _read_timeline(os.path.join(folder, "emissions_timeline.csv"))
    intensities = {}
    for building, increments, ev in _supplemental_energy(
        workspace, buildings, towers, dates
    ):
        periods = _emission_periods(
            os.path.join(folder, "timeline", building + ".csv")
        )
        if ev.any():
            if "GRID" not in intensities:
                intensities["GRID"] = _emission_intensity(workspace, "GRID", len(dates))
            removed = numeric(ev * intensities["GRID"], f"{building}/EV emissions")
            # Final-energy inputs were already rounded before CEA calculated
            # emissions. Allow their accumulated precision in yearly results.
            hourly_tolerance = (
                EMISSION_ROUNDING + ENERGY_ROUNDING * abs(intensities["GRID"])
            )
            annual_tolerance = (
                EMISSION_ROUNDING + ENERGY_ROUNDING * abs(intensities["GRID"]).sum()
            )
            result["E_sys_GRID_kgCO2e"] = _subtract_ev(
                result["E_sys_GRID_kgCO2e"], removed,
                "E_sys_GRID_kgCO2e", len(buildings) * hourly_tolerance
            )
            timeline.loc[periods, "operation_E_sys_kgCO2e"] = _subtract_ev(
                timeline.loc[periods, "operation_E_sys_kgCO2e"], removed.sum(),
                f"{building}/operation_E_sys_kgCO2e",
                len(buildings) * annual_tolerance
            )
            summary.loc[[building], "operation_kgCO2e"] = _subtract_ev(
                summary.loc[[building], "operation_kgCO2e"],
                removed.sum() * len(periods), f"{building}/operation_kgCO2e",
                len(periods) * annual_tolerance + EMISSION_ROUNDING
            )
        annual = 0.0
        for (col, carrier), energy in increments.items():
            if not energy.any():
                continue
            if carrier not in intensities:
                intensities[carrier] = _emission_intensity(
                    workspace, carrier, len(dates)
                )
            increment = numeric(energy * intensities[carrier], col)
            _add_column(result, col[:-4] + "_" + carrier + "_kgCO2e", increment)
            timeline_col = "operation_" + col[:-4] + "_kgCO2e"
            if timeline_col not in timeline:
                timeline[timeline_col] = 0.0
            yearly_increment = increment.sum()
            timeline.loc[periods, timeline_col] += yearly_increment
            annual += yearly_increment
        summary.at[building, "operation_kgCO2e"] += annual * len(periods)

    columns = [
        col for col in result
        if col.endswith("_kgCO2e") and col != "TOTAL_kgCO2e"
    ]
    result["TOTAL_kgCO2e"] = result[columns].sum(axis = 1)
    _write_corrected(summary.reset_index(), analysis, "emissions_buildings.csv")
    _write_corrected(timeline.reset_index(), analysis, "emissions_timeline.csv")
    return _write_corrected(result, analysis, "emissions_operational.csv")


# ----------------------------------------------------------------------- #
# calculate omitted energy contributions by building
def _supplemental_energy(workspace, buildings, towers, dates):
    """Yield (building, {(load, carrier): hourly kWh}, EV hourly kWh).

    Process heating uses hot-water supply; omitted cooling services use
    space cooling. Energy is load / efficiency; CT fans add
    (load + energy) * aux_power to GRID. EV is returned separately for removal
    from the E_sys electricity that CEA has already included.
    """
    for building, supply in buildings.items():
        fp_demand = os.path.join(
            workspace, "outputs", "data", "demand", building + ".csv"
        )
        demand, _ = read_hourly(fp_demand, dates)
        ev = _ev_energy(workspace, building, dates)
        electricity = numeric(
            demand["E_sys_kWh"], f"{building}/demand/E_sys_kWh", nonnegative = True
        )
        _subtract_ev(electricity, ev, f"{building}/demand/E_sys_kWh")
        increments = {}
        for col, service in LOADS.items():
            if col not in demand:
                raise ValueError(f"Missing system load {col}: {building}")
            load = numeric(demand[col], f"{building}/{col}", nonnegative = True)
            if not load.any():
                continue
            system = supply.get(service) or {}
            carrier = system.get("carrier")
            if (
                system.get("scale") != "BUILDING"
                or not _valid_name(carrier)
                or carrier + "_kWh" in (
                    set(BASE_LOADS) | set(LOADS) | {"TOTAL_kWh"}
                )
            ):
                raise ValueError(
                    f"Missing or invalid building supply: {building}/{col}"
                )
            try:
                efficiency = float(system.get("efficiency"))
            except (TypeError, ValueError) as error:
                raise ValueError(f"Invalid efficiency: {building}/{col}") from error
            if not math.isfinite(efficiency) or efficiency <= 0:
                raise ValueError(
                    f"Invalid efficiency: {building}/{col}: {efficiency}"
                )
            energy = numeric(load / efficiency, f"{building}/{col}")
            increments[col, carrier] = energy
            code = system.get("tertiary_component")
            if (
                service == "space_cooling"
                and isinstance(code, str) and code.startswith("CT")
            ):
                try:
                    factor = float(towers.get(code))
                except (TypeError, ValueError) as error:
                    raise ValueError(
                        f"Missing or invalid cooling tower aux_power: {code}"
                    ) from error
                if not math.isfinite(factor) or factor < 0:
                    raise ValueError(f"Invalid cooling tower aux_power: {code}")
                fan = numeric((load + energy) * factor, f"{building}/{code}")
                increments[col, "GRID"] = increments.get((col, "GRID"), 0.0) + fan
        yield building, increments, ev


# ----------------------------------------------------------------------- #
# read hourly EV charging retained by the occupancy model

def _ev_energy(workspace, building, dates):
    """Read aligned nonnegative Ev_W; hourly mean W / 1000 is hourly kWh."""
    fp = os.path.join(workspace, "outputs", "data", "occupancy", building + ".csv")
    occupancy, _ = read_hourly(fp, dates)
    if "Ev_W" not in occupancy:
        raise ValueError(f"Missing EV charging column Ev_W: {fp}")
    return numeric(occupancy["Ev_W"], f"{fp}/Ev_W", nonnegative = True) / 1000.0


# ----------------------------------------------------------------------- #
# subtract EV while allowing only small CSV-rounding deficits

def _subtract_ev(values, removed, label, tolerance = ENERGY_ROUNDING):
    """Subtract EV, reject material deficits and clamp rounding-only negatives.

    Signed emission factors are allowed: preserve originally negative values
    and negative removals, such as a database's negative grid intensity.
    """
    values = numeric(values, label)
    result = numeric(values - removed, label)
    nonnegative = (values >= 0) & (removed >= 0)
    if (nonnegative & (result < -tolerance)).any():
        raise ValueError(f"EV charging exceeds original values: {label}")
    return result.mask(nonnegative & (result < 0), 0.0)


# ----------------------------------------------------------------------- #
# resolve analysis inputs and cooling tower factors
def correction_inputs(workspace, what_if_name = None):
    """Return analysis path, standalone supplies and cooling-tower factors.

    what_if_name defaults to the workspace name; YAML precedes legacy JSON.
    CT lookup uses the first matching table and capacity segment.
    """
    workspace = os.path.abspath(workspace)
    name = os.path.basename(workspace) if what_if_name is None else what_if_name
    analysis = os.path.join(workspace, "outputs", "data", "analysis", name)
    fp_config = os.path.join(analysis, "configuration.yml")
    if not os.path.isfile(fp_config):
        fp_config = os.path.join(analysis, "configuration.json")
    with open(fp_config, encoding = "utf-8") as f:
        config = json.load(f) if fp_config.endswith(".json") else yaml.safe_load(f)
    buildings = config.get("buildings") if isinstance(config, dict) else None
    if not isinstance(buildings, dict) or not buildings:
        raise ValueError(
            f"Missing CEA4 building supply configuration: {fp_config}"
        )
    if (config.get("metadata") or {}).get("network_name") or config.get("plants"):
        raise NotImplementedError("Corrections support standalone CEA4 buildings only.")

    codes = set()
    for building, supply in buildings.items():
        if not _valid_name(building):
            raise ValueError(f"Invalid building name: {building}")
        if any(
            isinstance(service, dict) and service.get("scale") == "DISTRICT"
            for service in supply.values()
        ):
            raise NotImplementedError("District supply is not supported by corrections.")
        code = (supply.get("space_cooling") or {}).get("tertiary_component")
        if isinstance(code, str) and code.startswith("CT"):
            codes.add(code)
    towers = {}
    if codes:
        pattern = os.path.join(
            workspace, "inputs", "database", "COMPONENTS", "CONVERSION", "*.csv"
        )
        for fp in sorted(glob.glob(pattern)):
            with open(fp, encoding = "utf-8-sig", newline = "") as f:
                for row in csv.DictReader(f):
                    code = (row.get("code") or "").strip()
                    if code in codes and code not in towers:
                        towers[code] = row.get("aux_power")
    return analysis, buildings, towers


# ----------------------------------------------------------------------- #
# load carrier emission factors
def _emission_intensity(workspace, carrier, hours):
    """Repeat GHG_kgCO2MJ factors in CSV row order and multiply by 3.6.
    Return kgCO2e/kWh; DH, DC, NONE and SOLAR have zero point-of-use emissions.
    """
    if carrier in ZERO_EMISSION_CARRIERS:
        return 0.0
    fp = os.path.join(
        workspace, "inputs", "database", "COMPONENTS",
        "FEEDSTOCKS", "FEEDSTOCKS_LIBRARY", carrier + ".csv"
    )
    factors = _read_csv(fp)
    if factors.empty or "GHG_kgCO2MJ" not in factors:
        raise ValueError(f"Missing emission factors GHG_kgCO2MJ: {fp}")
    values = numeric(factors["GHG_kgCO2MJ"], f"emission factor {carrier}")
    return values.to_numpy().take(range(hours), mode = "wrap") * 3.6


# ----------------------------------------------------------------------- #
# read CSV data and normalize energy and emission values
def _read_csv(fp):
    """Read CSV data and convert energy/emission columns to finite floats."""
    df = pd.read_csv(fp, float_precision = "round_trip")
    for col in df:
        if col.endswith(("_kWh", "_MWh", "_kgCO2e")):
            df[col] = numeric(df[col], f"{fp}/{col}").astype(float)
    return df


# ----------------------------------------------------------------------- #
# read hourly data and align timestamps
def read_hourly(fp, expected_dates = None):
    """Return hourly data and parsed dates, checking unique, aligned timestamps."""
    df = _read_csv(fp)
    if df.empty or "date" not in df:
        raise ValueError(f"Missing hourly date rows: {fp}")
    dates = pd.to_datetime(df["date"], errors = "raise")
    if dates.isna().any() or dates.duplicated().any():
        raise ValueError(f"Missing or duplicate timestamps: {fp}")
    if expected_dates is not None and not dates.equals(expected_dates):
        raise ValueError(f"Hourly timestamps do not match: {fp}")
    return df, dates


# ----------------------------------------------------------------------- #
# read building summaries
def _read_summary(fp, buildings):
    """Read a summary indexed by unique names; require all configured buildings."""
    summary = _read_csv(fp).set_index("name", verify_integrity = True)
    missing = set(buildings).difference(summary.index)
    if missing:
        raise ValueError(f"Missing building summary rows {sorted(missing)}: {fp}")
    return summary


# ----------------------------------------------------------------------- #
# read emission timelines
def _read_timeline(fp):
    """Read a nonempty emission timeline indexed by unique periods."""
    timeline = _read_csv(fp).set_index("period", verify_integrity = True)
    if timeline.empty:
        raise ValueError(f"Missing emission periods: {fp}")
    return timeline


# ----------------------------------------------------------------------- #
# identify active building emission periods
def _emission_periods(fp):
    """Return building timeline periods before the first demolition year."""
    timeline = _read_timeline(fp)
    periods = timeline.index
    if "Note" in timeline:
        demolished = timeline["Note"].fillna("").str.contains(
            "Demolished", regex = False
        )
        if demolished.any():
            periods = periods[periods < periods[demolished][0]]
    return periods


# ----------------------------------------------------------------------- #
# add values to an existing or new column
def _add_column(df, col, values):
    """Add values to a column, starting missing columns at zero."""
    df[col] = df.get(col, 0.0) + values


# ----------------------------------------------------------------------- #
# validate building and carrier names
def _valid_name(value):
    """Check that a building or carrier name is one nonempty path component."""
    return (
        isinstance(value, str) and value not in ("", ".", "..")
        and os.path.basename(value) == value
    )


# ----------------------------------------------------------------------- #
# convert and validate numeric values
def numeric(values, label, nonnegative = False):
    """Convert values to finite numbers, optionally rejecting negatives."""
    values = pd.to_numeric(values, errors = "raise")
    if values.isna().any() or values.isin([math.inf, -math.inf]).any():
        raise ValueError(f"Non-finite values: {label}")
    if nonnegative and (values < 0).any():
        raise ValueError(f"Negative system load: {label}")
    return values


# ----------------------------------------------------------------------- #
# identify aggregate energy carrier columns
def carrier_columns(df, unit = "kWh"):
    """Find aggregate carrier columns, excluding system loads and totals."""
    excluded = {col[:-4] for col in BASE_LOADS + list(LOADS)} | {"TOTAL"}
    suffix = "_" + unit
    return [
        col for col in df
        if col.endswith(suffix) and col[:-len(suffix)] not in excluded
    ]


# ----------------------------------------------------------------------- #
# write corrected CSV output atomically
def _write_corrected(result, analysis, filename):
    """Atomically write correction/corr_<filename> and return its path.
    Format floats to three decimal places only when exporting.
    """
    folder = os.path.join(analysis, "correction")
    os.makedirs(folder, exist_ok = True)
    fp_corrected = os.path.join(folder, "corr_" + filename)
    fp_temp = None
    try:
        with tempfile.NamedTemporaryFile(
            mode = "w", encoding = "utf-8", newline = "", dir = folder,
            prefix = "corr_", suffix = ".tmp", delete = False
        ) as f:
            fp_temp = f.name
            result.to_csv(f, index = False, float_format = "%.3f")
        os.replace(fp_temp, fp_corrected)
    finally:
        if fp_temp is not None and os.path.exists(fp_temp):
            os.remove(fp_temp)
    return fp_corrected
