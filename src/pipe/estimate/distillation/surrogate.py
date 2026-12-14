# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script distills the surrogate RC model for building energy demand
estimation.
"""

import os
import sys
import json
import sqlite3
import numpy as np
import pandas as pd

from tqdm import tqdm
from ast import literal_eval
from contextlib import closing
from pathlib import Path
from collections import Counter

from . import model_1R1C, model_2R1C, model_2R2C, model_3R1C
from . import model_common as common


THERMAL_COLUMNS = [
    "T_out", "T_reference", "T_heat", "T_cool", "Q_internal", "Q_solar",
    "H_vent", "T_vent", "Q_heat", "Q_cool", "Q_heat_max", "Q_cool_max",
]


# ----------------------------------------------------------------------- #
# distill the surrogate RC model
def distill_surrogate_rc_model(config, args, model = "2R1C"):
    """Fit independent cooling/heating RC models per timeline category.

    Only electrically supplied sensible heating/cooling is controllable.
    Other electricity and non-electric sensible heat remain at baseline.
    Powers are in MW; hourly timeline MWh / dt (dt = 1 h) gives mean MW.
    """
    models = {
        "1R1C": model_1R1C, "2R1C": model_2R1C,
        "2R2C": model_2R2C, "3R1C": model_3R1C,
    }
    if model not in models:
        raise ValueError(f"Unknown surrogate model: {model}.")
    rc_model = models[model]

    # set the path and load the corrected inference mixtures
    fp_est = os.path.join(
        config.get("path", "data"), args.city, "estimation"
    )
    fp_exp = os.path.join(fp_est, "expertise")
    fp_src = os.path.join(fp_est, "aggregation", "timeline")
    fp_dmp = os.path.join(fp_est, "distillation", model)
    sys.path.append(os.path.join(config.get("path", "src"), "module"))
    reference, weights, counts = load_surrogate_weights(config, args)
    seasons = load_surrogate_seasons(config, args)
    categories = {f"{ut}_{cy.lower()}": (ut, cy) for ut, cy in reference}
    files = sorted(Path(fp_src).glob("*.csv"))
    if {fp.stem for fp in files} != set(categories):
        raise ValueError(
            "Timeline categories do not match inference references."
        )

    # fit and export categories independently, without rerunning CEA
    print(f"Distilling {model} surrogate models...")
    statuses = {season: Counter() for season in common.SEASONS.values()}
    cvrmse = {
        season: {"GRID": [], f"Q_{enduse}": []}
        for enduse, season in common.SEASONS.items()
    }
    for fp in tqdm(files):
        ut, cy = categories[fp.stem]
        timeline = pd.read_csv(fp, index_col = 0)
        dates = validate_hourly_dates(timeline.index, source = str(fp))
        target = timeline["GRID_typical (MWh)"].to_numpy(dtype = float)
        if not np.isfinite(target).all() or np.any(target < 0):
            raise ValueError(f"Invalid typical GRID load: {fp}.")
        data, properties = aggregate_expert_thermal(
            fp_exp, ut, cy, reference[ut, cy], weights[ut, cy], dates,
            include_mass = model in ["2R1C", "2R2C", "3R1C"]
        )
        data["GRID_reference"] = target
        const_type = (
            "RES" if ut == "residential" else "COM"
        ) + cy.removeprefix("S")
        if const_type not in seasons.index:
            raise ValueError(f"Unknown construction type: {const_type}.")
        for enduse, season in common.SEASONS.items():
            start = seasons.loc[const_type, f"hvac_{enduse}_starts"]
            end = seasons.loc[const_type, f"hvac_{enduse}_ends"]
            seasonal, segments = seasonal_inputs(data, enduse, start, end)
            periods = validation_periods(seasonal.index, segments)
            seasonal["period"] = np.select(
                [periods["calibration"], periods["validation"]],
                ["calibration", "validation"], default = "warmup"
            )
            parameters = rc_model.fit_surrogate_model(
                seasonal, properties, periods, enduse, segments
            )
            if counts[ut, cy] == 0 and parameters["status"] != "no_season":
                parameters["status"] = "empty"
                parameters["battery"]["enabled"] = False
            result = rc_model.reconstruct_surrogate(seasonal, parameters)
            metrics = validate_reconstruction(result, periods, enduse)
            reconciliation = np.abs(
                result["GRID_expert_reference"] - result["GRID_reference"]
            )
            parameters.update({
                "city": args.city, "use_type": ut, "construction_year": cy,
                "construction_type": const_type,
                "season_start": start, "season_end": end,
                "building_count": counts[ut, cy],
                "expert_group": reference[ut, cy]["ind"],
                "expert_weights": properties["expert_weights"],
                "baseline_GRID_reconciliation_max(MW)": (
                    float(reconciliation.max()) if len(result) else None
                ),
            })
            save_surrogate_info(
                os.path.join(fp_dmp, fp.stem, season), parameters, result, metrics
            )
            statuses[season][parameters["status"]] += 1
            for row in metrics:
                if (
                    row["period"] == "validation"
                    and row["target"] in cvrmse[season]
                    and np.isfinite(row["CVRMSE(%)"])
                ):
                    cvrmse[season][row["target"]].append(row["CVRMSE(%)"])
    for season in common.SEASONS.values():
        print(f"Surrogate {season} calibration: " + ", ".join(
            f"{count} {status}"
            for status, count in sorted(statuses[season].items())
        ))
        print(f"Surrogate {season} median CVRMSE (validation): " + ", ".join(
            (
                f"{target} {np.median(values):.4g}% (n={len(values)})"
                if values else f"{target} N/A (n=0)"
            )
            for target, values in cvrmse[season].items()
        ))


# ----------------------------------------------------------------------- #
# read the typical construction table used to prepare the expert inputs
def load_surrogate_seasons(config, args):
    fp = os.path.join(
        config.get("path", "data"), args.city, "preparation", "architecture",
        "typical", "ARCHETYPES", "CONSTRUCTION", "CONSTRUCTION_TYPES.csv"
    )
    columns = ["const_type"] + [
        f"hvac_{enduse}_{boundary}"
        for enduse in common.SEASONS for boundary in ["starts", "ends"]
    ]
    seasons = pd.read_csv(fp, usecols = columns, dtype = str)
    if seasons.isna().any().any() or seasons["const_type"].duplicated().any():
        raise ValueError(f"Missing or duplicate construction seasons: {fp}.")
    return seasons.set_index("const_type")


# ----------------------------------------------------------------------- #
# select a season and keep the opposite HVAC service at its fixed baseline
def seasonal_inputs(data, enduse, start, end):
    if start == end == "00|00":
        selected = np.array([], dtype = int)
    else:
        try:
            boundaries = pd.to_datetime(
                [f"{value}|2001" for value in [start, end]],
                format = "%d|%m|%Y"
            )
        except (ValueError, TypeError) as error:
            raise ValueError(
                f"Invalid {enduse} season: {start} to {end}."
            ) from error
        lower, upper = boundaries.month * 100 + boundaries.day
        day = data.index.month * 100 + data.index.day
        mask = (
            (day >= lower) & (day <= upper) if lower <= upper
            else (day >= lower) | (day <= upper)
        )
        selected = np.flatnonzero(mask)
    # Original row positions preserve CEA continuity across an omitted Feb 29.
    breaks = np.flatnonzero(np.diff(selected) > 1) + 1
    edges = np.r_[0, breaks, len(selected)] if len(selected) else np.array([0])
    segments = [(int(a), int(b)) for a, b in zip(edges[:-1], edges[1:])]
    result = data.iloc[selected].copy()
    result["segment"] = np.repeat(
        np.arange(len(segments)), [b - a for a, b in segments]
    )
    other = "cool" if enduse == "heat" else "heat"
    result["Q_HVAC_fixed"] = (
        result["Q_heat_fixed"] - result["Q_cool_fixed"]
        + common.ENDUSE_SIGN[other] * result[f"Q_{other}_reference"]
    )
    result["P_GRID_fixed"] += (
        result[f"k_GRID_{other}"] * result[f"Q_{other}_reference"]
    )
    result.drop(columns = [
        "Q_heat_fixed", "Q_cool_fixed", f"T_{other}", f"k_GRID_{other}",
        f"Q_{other}_reference", f"Q_{other}_max",
    ], inplace = True)
    return result, segments


# ----------------------------------------------------------------------- #
# load corrected, unrounded weights at the experts' actual physical scale
def load_surrogate_weights(config, args):
    from aggregation.anomaly import detect_load_anomalies, limit_building_height
    from aggregation.timeline import load_inference_settings, load_expert_reference

    fp_dir = os.path.join(config.get("path", "data"), args.city)
    fp_est = os.path.join(fp_dir, "estimation")
    fp_inf = os.path.join(
        fp_est, "prediction", "inference", "inference.db"
    )
    settings = load_inference_settings(fp_inf, args.city)
    fp_ref = os.path.join(
        os.path.dirname(fp_inf), settings["reference_dir"]
    )
    with open(os.path.join(fp_ref, "reference.json")) as f:
        reference = {literal_eval(k): v for k, v in json.load(f).items()}
    fp = os.path.join(fp_dir, "preparation", "imagery", "metadata.json")
    with open(fp) as f:
        metadata = json.load(f)
    info = {}
    for stage in ["train", "valid"]:
        fp = os.path.join(fp_est, "expertise", "dataset", stage + ".json")
        with open(fp) as f:
            info.update(json.load(f))
    scales = {"PT2": 60 * 60 * 18}
    for cluster in reference.values():
        for uid in cluster["uid"]:
            if uid not in scales:
                area = np.prod(
                    metadata[uid]["fov_shape"].split("x"), dtype = float
                )
                scales[uid] = area * float(info[uid]["height"])
    if any(not np.isfinite(v) or v <= 0 for v in scales.values()):
        raise ValueError(
            "Expert normalization scales must be finite and positive."
        )

    fp = os.path.join(fp_dir, "preparation", "parameter", "building.csv")
    df_bld = pd.read_csv(
        fp, usecols = ["uid", "area"], dtype = {"uid": str},
        keep_default_na = False
    )
    uids = df_bld["uid"]
    if uids.isna().any() or (uids == "").any() or uids.duplicated().any():
        raise ValueError("Building UIDs must be non-empty and unique.")
    anomaly_factors, _ = detect_load_anomalies(
        fp_inf, df_bld, load_expert_reference(fp_ref, ["typical"])
    )
    footprint_areas = df_bld.set_index("uid")["area"].astype(float).to_dict()
    uids = set(uids)
    completed = set()
    weights = {
        key: np.zeros(len(v["uid"])) for key, v in reference.items()
    }
    counts = dict.fromkeys(reference, 0)
    with closing(sqlite3.connect(
        Path(fp_inf).resolve().as_uri() + "?mode=ro", uri = True
    )) as connection:
        for uid, ut, cy, ht, group, blob, fov in connection.execute(
            "SELECT uid, ut, cy, ht, expert_group, wt, fov_scale "
            "FROM building"
        ):
            if uid not in uids:
                continue
            cluster = reference[ut, cy]
            wt = np.frombuffer(blob, dtype = "<f4").astype(float)
            if (
                wt.shape != weights[ut, cy].shape
                or group != cluster["ind"]
                or not np.isfinite(wt).all() or np.any(wt < 0)
                or not np.isfinite(ht * fov) or ht <= 0 or fov <= 0
            ):
                raise ValueError(f"Invalid expert mixture for {uid}.")
            ht = limit_building_height(ht, footprint_areas[uid])
            factor = anomaly_factors.get(uid, 1.0)
            weights[ut, cy] += wt * ht * fov / settings["load_scale"] * factor
            counts[ut, cy] += 1
            completed.add(uid)
    if completed != uids:
        raise ValueError("Some buildings are missing from inference.")
    for key, cluster in reference.items():
        weights[key] /= np.array([scales[uid] for uid in cluster["uid"]])
    return reference, weights, counts


# ----------------------------------------------------------------------- #
# validate complete hourly years; CEA and timeline year labels may differ
def validate_hourly_dates(values, dates = None, source = "hourly data"):
    index = pd.DatetimeIndex(pd.to_datetime(values))
    if len(index) != 8760 or index.hasnans or index.tz is not None:
        raise ValueError(
            f"Expected a complete non-leap hourly year: {source}."
        )
    # CEA retains the weather year label but omits February 29.
    expected = pd.date_range(
        start = f"{index[0].year}-01-01",
        end = f"{index[0].year}-12-31 23:00:00", freq = "h"
    )
    expected = expected[~((expected.month == 2) & (expected.day == 29))]
    if not index.equals(expected):
        raise ValueError(
            f"Expected a complete non-leap hourly year: {source}."
        )
    if dates is not None and not np.array_equal(
        index.strftime("%m-%d %H:%M:%S"), dates.strftime("%m-%d %H:%M:%S")
    ):
        raise ValueError(f"Hourly timestamps do not match: {source}.")
    return index


# ----------------------------------------------------------------------- #
# load physical inputs and separate electric sensible and fixed loads
def load_expert_thermal(fp_scn, building, dates, include_mass = False):
    from ceaforge.correction import correction_inputs

    analysis, supplies, _ = correction_inputs(fp_scn, "typical")
    fp_src = os.path.join(fp_scn, "outputs", "data", "thermal", building)
    with open(os.path.join(fp_src, "parameters.json")) as f:
        properties = json.load(f)
    fields = ["C", "H_envelope", "Af", "Q_heat_max", "Q_cool_max"]
    values = np.array([properties[k] for k in fields], dtype = float)
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError(f"Invalid expert thermal parameters: {fp_src}.")
    fp_csv = os.path.join(fp_src, "hourly.csv")
    df = pd.read_csv(fp_csv)
    if include_mass and (
        "T_mass" not in df or (
            properties["C"] > 0
            and not np.isfinite(
                df["T_mass"].to_numpy(dtype = float)
            ).all()
        )
    ):
        raise ValueError(
            f"Missing or non-finite expert mass temperature: {fp_csv}."
        )
    energy = pd.read_csv(os.path.join(
        analysis, "correction", f"corr_{building}.csv"
    ))
    source_dates = validate_hourly_dates(df["date"], dates, fp_src)
    energy_dates = validate_hourly_dates(energy["date"], dates, analysis)
    if not source_dates.equals(energy_dates):
        raise ValueError(
            f"Thermal and energy timestamps differ: {fp_scn}."
        )
    df = df[THERMAL_COLUMNS + (["T_mass"] if include_mass else [])].copy()
    numeric = (
        df[THERMAL_COLUMNS].drop(columns = ["T_heat", "T_cool"])
        .to_numpy(dtype = float)
    )
    if (
        not np.isfinite(numeric).all()
        or np.isinf(
            df[["T_heat", "T_cool"]].to_numpy(dtype = float)
        ).any()
    ):
        raise ValueError(f"Non-finite expert heat balance: {fp_src}.")
    positive = ["H_vent", "Q_heat", "Q_cool", "Q_heat_max", "Q_cool_max"]
    if (df[positive] < 0).any().any():
        raise ValueError(
            f"Negative expert conductance or sensible load: {fp_src}."
        )
    if (df["T_heat"] > df["T_cool"]).any():
        raise ValueError(
            f"Overlapping expert thermostat setpoints: {fp_src}."
        )

    # Corrected carrier columns include all fixed services and auxiliaries.
    columns = [c for c in energy if c.endswith("_GRID_kWh")]
    if not columns:
        raise ValueError(f"Missing GRID carrier columns: {analysis}.")
    grid = energy[columns].to_numpy(dtype = float) / 1e3
    if not np.isfinite(grid).all() or np.any(grid < 0):
        raise ValueError(f"Invalid expert GRID energy: {analysis}.")
    df["GRID_expert_reference"] = grid.sum(axis = 1)
    df["P_GRID_fixed"] = df["GRID_expert_reference"]
    for enduse, service, prefix in [
        ("heat", "space_heating", "Qhs_sys"),
        ("cool", "space_cooling", "Qcs_sys"),
    ]:
        system = supplies[building].get(service) or {}
        sensible = df.pop(f"Q_{enduse}").to_numpy()
        electrical = system.get("carrier") == "GRID"
        k = np.zeros(len(df))
        controllable = np.zeros(len(df))
        if electrical:
            k, controllable = _electric_sensible_load(
                energy, system, sensible, service, prefix, fp_scn
            )
            df["P_GRID_fixed"] -= k * controllable
        df[f"Q_{enduse}_reference"] = controllable
        df[f"Q_{enduse}_fixed"] = sensible - controllable
        df[f"k_GRID_{enduse}"] = k
        df[f"Q_{enduse}_max"] *= electrical
        if np.any((df[f"Q_{enduse}_max"] > 0) & df[f"T_{enduse}"].isna()):
            raise ValueError(
                f"Capacity without an enabled thermostat: {fp_scn}."
            )
    if (df["P_GRID_fixed"] < -1e-8).any():
        raise ValueError(f"Negative fixed expert electricity: {fp_scn}.")
    df["P_GRID_fixed"] = df["P_GRID_fixed"].clip(lower = 0)
    df.index = dates
    return df, properties


# ----------------------------------------------------------------------- #
# convert electric sensible loads while keeping latent demand and losses
def _electric_sensible_load(
    energy, system, sensible, service, prefix, fp_scn
):
    efficiency = float(system["efficiency"])
    if not np.isfinite(efficiency) or efficiency <= 0:
        raise ValueError(f"Invalid {service} efficiency: {fp_scn}.")
    values = energy[prefix + "_GRID_kWh"].to_numpy(dtype = float) / 1e3
    total = energy[prefix + "_kWh"].to_numpy(dtype = float) / 1e3
    if not np.isfinite(total).all() or np.any(total < 0):
        raise ValueError(f"Invalid {service} system load: {fp_scn}.")

    # Keep latent demand and losses fixed; guard output rounding at zero.
    total = np.maximum(total, sensible)
    k = np.divide(
        values, total, out = np.full(len(sensible), 1 / efficiency),
        where = (total > 0) & (values > 0)
    )
    if np.any((values == 0) & (sensible / efficiency > 1e-6)):
        raise ValueError(
            f"Missing electric sensible conversion: {fp_scn}."
        )
    # CEA rounds carrier kWh to three decimals. A sub-Wh thermal remainder
    # with zero reported electricity stays a fixed heat input.
    controllable = np.where(values > 0, sensible, 0.0)
    return k, controllable


# ----------------------------------------------------------------------- #
# combine repeated experts and aggregate a single equivalent category
def aggregate_expert_thermal(
    fp_exp, ut, cy, cluster, weights, dates, include_mass = False
):
    combined = {}
    for slot, (uid, weight) in enumerate(zip(cluster["uid"], weights)):
        item = combined.setdefault(
            uid, {"uid": uid, "slot": slot, "weight": 0.0}
        )
        item["weight"] += float(weight)
    properties = {
        "C": 0.0, "H_envelope": 0.0, "Af": 0.0,
        "expert_weights": list(combined.values()),
    }
    columns = [
        "T_out", "T_reference", "Q_internal", "Q_solar",
        "H_vent", "T_vent",
        "P_GRID_fixed", "GRID_expert_reference",
    ] + [
        f"{name}_{x}" for x in ["heat", "cool"]
        for name in ["T", "k_GRID", "fallback", "capacity"]
    ]
    # Q_reference, Q_fixed and Q_max have explicit export units and roles.
    columns += [
        f"Q_{x}_{suffix}" for x in ["heat", "cool"]
        for suffix in ["reference", "fixed", "max"]
    ]
    if include_mass:
        columns.append("T_mass_reference")
    df = pd.DataFrame(0.0, index = dates, columns = columns)
    area_temperature = np.zeros(len(dates))
    weather = None
    for item in combined.values():
        uid, slot, weight = item["uid"], item["slot"], item["weight"]
        if weight == 0:
            continue
        fp_scn = os.path.join(fp_exp, "cea", f"{ut}_{cy}", f"R{slot}")
        building = "B00001" if uid == "PT2" else uid
        data, prop = load_expert_thermal(
            fp_scn, building, dates, include_mass = include_mass
        )
        if weather is None:
            weather = data["T_out"].to_numpy()
        elif not np.allclose(
            data["T_out"], weather, rtol = 0, atol = 1e-6
        ):
            raise ValueError(f"Expert weather does not match: {fp_scn}.")
        for key in ["C", "H_envelope", "Af"]:
            properties[key] += weight * prop[key]
        for col in [
            "Q_internal", "Q_solar", "H_vent", "P_GRID_fixed",
            "GRID_expert_reference",
        ]:
            df[col] += weight * data[col]
        df["T_reference"] += weight * prop["C"] * data["T_reference"]
        if include_mass and prop["C"] > 0:
            df["T_mass_reference"] += weight * prop["C"] * data["T_mass"]
        area_temperature += (
            weight * prop["Af"] * data["T_reference"].to_numpy()
        )
        df["T_vent"] += weight * data["H_vent"] * data["T_vent"]
        for x in ["heat", "cool"]:
            for suffix in ["reference", "fixed", "max"]:
                col = f"Q_{x}_{suffix}"
                df[col] += weight * data[col]
            df[f"T_{x}"] += (
                weight * data[f"Q_{x}_max"] * data[f"T_{x}"].fillna(0)
            )
            df[f"k_GRID_{x}"] += (
                weight * data[f"Q_{x}_reference"] * data[f"k_GRID_{x}"]
            )
            capacity = prop[f"Q_{x}_max"] * (data[f"k_GRID_{x}"] > 0)
            df[f"fallback_{x}"] += weight * capacity * data[f"k_GRID_{x}"]
            df[f"capacity_{x}"] += weight * capacity
    if weather is None:
        uid = cluster["uid"][0]
        building = "B00001" if uid == "PT2" else uid
        fp = os.path.join(
            fp_exp, "cea", f"{ut}_{cy}", "R0", "outputs",
            "data", "thermal", building, "hourly.csv"
        )
        source = pd.read_csv(fp, usecols = ["date", "T_out"])
        validate_hourly_dates(source["date"], dates, fp)
        weather = source["T_out"].to_numpy(dtype = float)
        if not np.isfinite(weather).all():
            raise ValueError(f"Invalid city weather: {fp}.")
    df["T_out"] = weather
    if properties["C"] > 0:
        df["T_reference"] /= properties["C"]
    else:
        df["T_reference"] = (
            area_temperature / properties["Af"]
            if properties["Af"] > 0 else weather
        )
    if include_mass:
        df["T_mass_reference"] = (
            df["T_mass_reference"] / properties["C"]
            if properties["C"] > 0 else np.nan
        )
    df["T_vent"] = np.divide(
        df["T_vent"].to_numpy(), df["H_vent"].to_numpy(),
        out = weather.copy(), where = df["H_vent"].to_numpy() > 0
    )
    for x in ["heat", "cool"]:
        df[f"T_{x}"] = np.divide(
            df[f"T_{x}"].to_numpy(), df[f"Q_{x}_max"].to_numpy(),
            out = np.full(len(df), np.nan),
            where = df[f"Q_{x}_max"].to_numpy() > 0,
        )
        fallback = np.divide(
            df[f"fallback_{x}"].to_numpy(), df[f"capacity_{x}"].to_numpy(),
            out = np.zeros(len(df)),
            where = df[f"capacity_{x}"].to_numpy() > 0,
        )
        df[f"k_GRID_{x}"] = np.divide(
            df[f"k_GRID_{x}"].to_numpy(),
            df[f"Q_{x}_reference"].to_numpy(),
            out = fallback, where = df[f"Q_{x}_reference"].to_numpy() > 0,
        )
        df.drop(
            columns = [f"fallback_{x}", f"capacity_{x}"], inplace = True
        )
    if (df["T_heat"] > df["T_cool"]).any():
        raise ValueError(
            f"Overlapping equivalent thermostat setpoints: {ut}_{cy}."
        )
    return df, properties


# ----------------------------------------------------------------------- #
# separate calibration and holdout hours after the initial warmup
def validation_periods(dates, segments):
    valid = np.zeros(len(dates), dtype = bool)
    for start, stop in segments:
        valid[start + 168:stop] = True
    holdout = np.asarray(dates.day > dates.days_in_month - 7)
    return {
        "calibration": valid & ~holdout, "validation": valid & holdout,
        "season": valid,
    }


# ----------------------------------------------------------------------- #
# report load, temperature and independent expert/timeline agreement
def validate_reconstruction(result, periods, enduse):
    rows = []
    targets = {
        name: (name + "_reference", name + "_model")
        for name in ["GRID", f"Q_{enduse}", "T"]
    }
    targets.update({
        "T_driven": ("T_reference", "T_driven_model"),
        "GRID_expert": ("GRID_reference", "GRID_expert_reference"),
    })
    if "T_mass_model" in result:
        targets.update({
            "T_mass": ("T_mass_reference", "T_mass_model"),
            "T_mass_driven": ("T_mass_reference", "T_mass_driven_model"),
        })
    for name, columns in targets.items():
        for period, selected in periods.items():
            values = result.loc[selected, list(columns)].to_numpy(
                dtype = float
            )
            rows.append(_reconstruction_metrics(name, period, values))
    return rows


# ----------------------------------------------------------------------- #
# calculate one target's metrics over the finite pairs in a single period
def _reconstruction_metrics(name, period, values):
    values = values[np.isfinite(values).all(axis = 1)]
    row = {
        "target": name, "period": period, "n_hour": len(values),
        **dict.fromkeys([
            "RMSE", "MAE", "CVRMSE(%)", "NMBE(%)", "R2",
            "energy_bias(MWh)", "peak_bias(MW)",
        ], np.nan),
    }
    if len(values):
        reference, model = values.T
        error = model - reference
        row["RMSE"] = float(np.sqrt(np.mean(error ** 2)))
        row["MAE"] = float(np.mean(np.abs(error)))
        variance = float(np.sum((reference - reference.mean()) ** 2))
        if variance > 1e-20:
            row["R2"] = 1 - float(np.sum(error ** 2)) / variance
        if not name.startswith("T"):
            row["energy_bias(MWh)"] = float(error.sum())
            row["peak_bias(MW)"] = float(model.max() - reference.max())
            if reference.mean() > 0:
                row["CVRMSE(%)"] = (
                    100 * row["RMSE"] / float(reference.mean())
                )
                row["NMBE(%)"] = (
                    100 * float(error.mean()) / float(reference.mean())
                )
    return row


# ----------------------------------------------------------------------- #
# atomically replace individual artifacts only after serialization succeeds
def save_surrogate_info(fp_dmp, parameters, result, metrics):
    os.makedirs(fp_dmp, exist_ok = True)
    with open(os.path.join(fp_dmp, "surrogate.json.tmp"), "w") as f:
        json.dump(parameters, f, indent = 4, allow_nan = False)
    result.to_csv(
        os.path.join(fp_dmp, "recon.csv.tmp"), index_label = "datetime"
    )
    pd.DataFrame(metrics).to_csv(
        os.path.join(fp_dmp, "metric.csv.tmp"), index = False
    )
    for name in ["surrogate.json", "recon.csv", "metric.csv"]:
        fp = os.path.join(fp_dmp, name)
        os.replace(fp + ".tmp", fp)
