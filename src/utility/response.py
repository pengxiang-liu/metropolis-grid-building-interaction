# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""Download the FLEXLAB data, simulate calibrated CEA responses and export curves."""

import re
import sys
import json
import gzip
import argparse
import configparser
import subprocess
import urllib.request
from pathlib import Path
from dataclasses import fields
from types import SimpleNamespace


COMMIT = "6fb3b30543ad7e1ffea8a4b131d88c7c752d32d2"
PREFIX = "hil_flexlab_model/Resources/"
FILES = {
    "HIL2021_x1a.csv": PREFIX + "FlexlabData/HIL2021_x1a.csv",
    "HIL2021_x1b.csv": PREFIX + "FlexlabData/HIL2021_x1b.csv",
    "US_Berkeley_20210913.epw": (
        PREFIX + "weatherdata/US_Berkeley_20210913.epw"
    ),
    "X1-2021-V8_v2_NoInternalGain.idf": (
        PREFIX + "energyPlusFiles/X1-2021-V8_v2_NoInternalGain.idf"
    ),
    "README_upstream.md": "README.md",
    "License.txt": "License.txt",
}
TRAIN_DAYS = {
    "a": ["2021-08-30", "2021-08-31", "2021-09-02"],
    "b": ["2021-08-24", "2021-08-25", "2021-09-02"],
}
HOLDOUT = "2021-09-03"
PARAMETER_NAMES = [
    "capacity_Wh_m2K", "conductance_multiplier", "solar_multiplier",
    "outdoor_flow_m3s", "supply_air_C", "thermostat_offset_C",
    "mass_initial_offset_C",
]


# ----------------------------------------------------------------------- #
# run the complete reference experiment
def main(config, args):

    # set the paths
    fp_tmp = Path(config.get("path", ".tmp"))
    fp_src = fp_tmp / "download" / "dataset" / "LBNL-HIL4DF"
    fp_sbx = fp_tmp / "sandbox" / "evaluation" / "response"
    fp_mod = Path(config.get("path", "src")) / "module"
    fp_doc = Path(config.get("path", "docs")) / args.jnl / args.doc
    fp_out = fp_doc / "data" / "tabular" / "evaluate_response.csv"
    fp_log = fp_sbx / "simulation.log"

    # run the model and export its results inside the CEA environment
    if args.simulate:
        simulate_response(fp_src, fp_sbx, fp_mod, fp_out)
        return

    acquire_dataset(fp_src)
    fp_sbx.mkdir(parents = True, exist_ok = True)
    # Import the launcher without loading CEA's scientific dependencies.
    sys.path.insert(0, str(fp_mod / "ceaforge"))
    from check import get_python_command, get_environment
    command = get_python_command(config.get("exec", "cea4"))
    command += [str(Path(__file__).resolve()), "--simulate",
                "--jnl", args.jnl, "--doc", args.doc]
    print(f"Calibrating A/B and simulating eight days; log: {fp_log}",
          flush = True)
    with open(fp_log, "w", encoding = "utf-8") as log:
        subprocess.run(command, env = get_environment(), stdout = log,
                       stderr = subprocess.STDOUT, check = True)
    print(f"Exported response curves to {fp_out}")


# ----------------------------------------------------------------------- #
# read raw GitHub content, including range-limited gzip responses
def download_file(url):

    chunks, start, total = [], 0, 1
    while start < total:
        request = urllib.request.Request(url, headers = {
            "User-Agent": "metropolis-response",
            "Accept-Encoding": "gzip",
            "Range": f"bytes={start}-{start + 512 * 1024 - 1}",
        })
        with urllib.request.urlopen(request, timeout = 60) as response:
            chunk = response.read()
            encoding = response.headers.get("Content-Encoding")
            if response.status == 200:
                if start:
                    raise ValueError("Server ignored a continuation range.")
                chunks = [chunk]
                break
            span, length = response.headers["Content-Range"].split("/")
            first, last = map(int, span.removeprefix("bytes ").split("-"))
            if first != start or len(chunk) != last - first + 1:
                raise ValueError(f"Incomplete download: {url}")
            chunks.append(chunk)
            start, total = last + 1, int(length)
    data = b"".join(chunks)
    return gzip.decompress(data) if encoding == "gzip" else data


# ----------------------------------------------------------------------- #
# download missing reference files and reuse existing ones
def acquire_dataset(fp_src):

    # set the paths
    fp_jsn = fp_src / "source_manifest.json"
    url_base = f"https://raw.githubusercontent.com/LBNL-ETA/HIL4DF/{COMMIT}"

    # download missing reference files
    fp_src.mkdir(parents = True, exist_ok = True)
    records = []
    for name, relative in FILES.items():
        fp_dst = fp_src / name
        url = f"{url_base}/{relative}"
        if not fp_dst.is_file():
            print(f"Downloading {name} ...", flush = True)
            fp_tmp = fp_dst.with_suffix(fp_dst.suffix + ".partial")
            fp_tmp.write_bytes(download_file(url))
            fp_tmp.replace(fp_dst)
        records.append({
            "file": name, "source": url, "bytes": fp_dst.stat().st_size,
        })

    # record the source version and file locations
    with open(fp_jsn, "w", encoding = "utf-8") as f:
        json.dump({"commit": COMMIT, "files": records}, f, indent = 2)


# ----------------------------------------------------------------------- #
# fit once per cell and predict its three calibration days and holdout day
def simulate_response(fp_src, fp_sbx, fp_mod, fp_out):

    import cea
    import pandas as pd

    # set the paths
    fp_flg = fp_sbx / "completed.json"
    fp_csv = fp_sbx / "baseline_metrics.csv"

    # prepare the runtime and reference data
    sys.path.insert(0, str(fp_mod))
    import ceaforge.runner  # Apply the same runtime guards as the project.
    fp_flg.unlink(missing_ok = True)
    cells = prepare(fp_src, fp_sbx)

    # calibrate each cell and export all eight simulated days
    metrics, frames = [], []
    for cell, (hourly, minute, geom) in cells.items():
        fp_fit = fp_sbx / f"fit_{cell}.json"
        dates = TRAIN_DAYS[cell]
        model = CellModel(geom)
        print(f"Calibrating cell {cell.upper()}: {dates}", flush = True)
        fit = calibrate(model, hourly, minute, dates)
        with open(fp_fit, "w", encoding = "utf-8") as f:
            json.dump(fit, f, indent = 2)
        for date in dates + [HOLDOUT]:
            day = day_frame(hourly, minute, date)
            frame, errors = simulate_day(fp_sbx, cell, date, day, model, fit)
            frames.append(frame)
            metrics.extend(errors)

    # save metrics and the experiment completion record
    pd.DataFrame(metrics).to_csv(fp_csv, index = False)
    fp_out.parent.mkdir(parents = True, exist_ok = True)
    pd.concat(frames).to_csv(fp_out, index = False, float_format = "%.8f")
    record = {
        "commit": COMMIT, "CEA_version": cea.__version__,
        "training_days": TRAIN_DAYS, "holdout": HOLDOUT,
        "model": "CEA SIA 2044 / central AC, equivalent single thermal zone",
        "solar": "EPW and pvlib isotropic transposition; no Radiance",
        "power": "Chilled-water thermal power / COP 2.9 + fans + auxiliaries",
        "temperature": "Area-weighted zone temperature, last five minutes",
        "clock": ("PDT (UTC-07:00); power interval start, "
                  "temperature interval end"),
        "initial_state": "Previous day's last five minutes; no intraday reset",
        "forcing": "Weather, light/plug loads and commanded setpoints only",
    }
    with open(fp_flg, "w", encoding = "utf-8") as f:
        json.dump(record, f, indent = 2)
    print("Completed eight cell/day simulations.", flush = True)


# ----------------------------------------------------------------------- #
# read IDF objects after removing inline comments
def parse_idf(fp_idf):

    text = re.sub(r"![^\r\n]*", "", Path(fp_idf).read_text(encoding = "utf-8"))
    return [[v.strip() for v in block.split(",")]
            for block in text.split(";") if block.strip()]


# ----------------------------------------------------------------------- #
# calculate polygon area and outward normal
def polygon(vertices):

    import numpy as np

    edges = np.roll(vertices, -1, axis = 0)
    normal = np.cross(vertices, edges).sum(axis = 0) / 2
    area = float(np.linalg.norm(normal))
    return area, normal / area


# ----------------------------------------------------------------------- #
# extract the conditioned area, envelope and equivalent thermal boundaries
def geometry(fp_idf, cell):

    import numpy as np

    # read the conditioned zones and their construction layers
    objects = parse_idf(fp_idf)
    lookup = {o[1]: o for o in objects if len(o) > 1}
    zone_names = ["North-Zone", "Core-Zone", "South-Zone"]
    selected = [o[1] for o in objects if o[0] == "Zone"
                and f"Zone{cell.upper()}-" in o[1]
                and any(name in o[1] for name in zone_names)]

    # collect opaque surfaces and window openings
    surfaces = {}
    for o in objects:
        if o[0] != "BuildingSurface:Detailed":
            continue
        vertices = np.array([float(v) for v in o[12:]]).reshape(-1, 3)
        area, normal = polygon(vertices)
        surfaces[o[1]] = dict(
            name = o[1], kind = o[2].lower(), construction = o[3], zone = o[4],
            boundary = o[6], adjacent = o[7], area = area, normal = normal,
            vertices = vertices, opening_area = 0.0,
        )

    windows = []
    for o in objects:
        if o[0] != "FenestrationSurface:Detailed" or o[4] not in surfaces:
            continue
        parent = surfaces[o[4]]
        v = np.array([float(x) for x in o[10:]]).reshape(-1, 3)
        area, _ = polygon(v)
        parent["opening_area"] += area
        if (parent["zone"] in selected and o[2].lower() == "window"
                and parent["boundary"] == "Outdoors"):
            windows.append(dict(name = o[1], area = area,
                                normal = parent["normal"],
                                **assembly(lookup, o[3])))

    # aggregate equivalent-zone areas and exterior conductances
    floors = [s for s in surfaces.values()
              if s["zone"] in selected and s["kind"] == "floor"]
    area = sum(s["area"] for s in floors)
    zone_areas = {s["zone"]: s["area"] for s in floors}
    height = max(s["vertices"][:, 2].max() for s in surfaces.values()
                 if s["zone"] in selected)
    exterior = [s for s in surfaces.values()
                if f"Zone{cell.upper()}" in s["zone"]
                and s["boundary"] == "Outdoors"]
    opaque = []
    for s in exterior:
        p = assembly(lookup, s["construction"])
        opaque.append(dict(name = s["name"],
                           area = s["area"] - s["opening_area"],
                           normal = s["normal"], **p))
    h_op = sum(s["area"] * s["U"] for s in opaque)
    h_ground = sum(s["area"] * assembly(lookup, s["construction"])["U"] * .7
                   for s in floors)

    # Internal partitions are counted once. These areas are retained in the
    # SIA node coupling; auxiliary/plenum air shares the equivalent zone.
    counted = set()
    a_total, capacity = 0., 0.
    for s in surfaces.values():
        if s["zone"] not in selected or s["name"] in counted:
            continue
        counted.add(s["name"])
        adjacent = surfaces.get(s["adjacent"])
        if adjacent is not None and adjacent["zone"] in selected:
            counted.add(s["adjacent"])
        a_total += s["area"]
        p = assembly(lookup, s["construction"])
        capacity += (s["area"] - s["opening_area"]) * p["capacity"]
    weights = np.array([zone_areas[next(z for z in selected if term in z)]
                        for term in zone_names]) / area
    result = dict(
        cell = cell, area_m2 = area, height_m = height,
        total_internal_area_m2 = a_total,
        window_area_m2 = sum(s["area"] for s in windows),
        Htr_op_WK = h_op + h_ground,
        Htr_w_WK = sum(s["area"] * s["U"] for s in windows),
        layer_capacity_JK = capacity, zone_weights = weights.tolist(),
        windows = windows, opaque = opaque, conditioned_zones = selected,
    )
    return result


# ----------------------------------------------------------------------- #
# calculate thermal properties from an IDF construction's material layers
def assembly(lookup, name):

    layers = [lookup[n] for n in lookup[name][2:] if n]
    resistance, capacity = .17, 0.
    absorptance, shgc = .7, None
    for layer in layers:
        kind = layer[0]
        if kind == "Material":
            resistance += float(layer[3]) / float(layer[4])
            capacity += float(layer[3]) * float(layer[5]) * float(layer[6])
        elif kind in ("Material:NoMass", "Material:AirGap"):
            resistance += float(layer[3] if kind == "Material:NoMass"
                                else layer[2])
        elif kind == "WindowMaterial:SimpleGlazingSystem":
            return dict(U = float(layer[2]), capacity = 0., alpha = .7,
                        shgc = float(layer[3]))
        elif kind == "WindowMaterial:Glazing":
            resistance += float(layer[4]) / float(layer[14])
            transmittance, reflectance = float(layer[5]), float(layer[6])
            shgc = transmittance + .25 * (1 - transmittance - reflectance)
        elif kind == "WindowMaterial:Gas":
            resistance += float(layer[3]) / .025
    if layers[0][0] == "Material":
        absorptance = float(layers[0][8])
    return dict(U = 1 / resistance, capacity = capacity,
                alpha = absorptance, shgc = shgc)


# ----------------------------------------------------------------------- #
# aggregate minute measurements with explicit coverage requirements
def read_cell(fp_src, cell, geom):

    import numpy as np
    import pandas as pd

    # set the paths
    fp_csv = fp_src / f"HIL2021_x1{cell}.csv"

    # read and check the minute measurement grid
    raw = pd.read_csv(fp_csv, parse_dates = ["time"]).set_index("time")
    expected = pd.date_range("2021-08-15", "2021-09-14",
                             inclusive = "left", freq = "min")
    if not raw.index.equals(expected):
        raise ValueError(f"Unexpected minute grid or duplicates in cell {cell}")

    # aggregate zone temperatures, internal gains and HVAC power
    prefix = "1" + cell.upper()
    tcols = [f"{prefix}-VAV{i}-Zn_Temp" for i in [1, 2, 3]]
    spcols = [f"{prefix}-VAV{i}-OccupiedCoolingSetpt" for i in [1, 2, 3]]
    weights = np.array(geom["zone_weights"])
    minute = pd.DataFrame(index = raw.index)
    minute["T_air_C"] = (raw[tcols] * weights).sum(axis = 1, min_count = 3)
    minute["T_set_C"] = (raw[spcols] * weights).sum(axis = 1, min_count = 3)
    minute["T_out_C"] = raw[prefix + "-OAT-1"]
    for key, token in [("light_W", "light_power"), ("plug_W", "plug_power")]:
        cols = [c for c in raw if token in c]
        minute[key] = raw[cols].sum(axis = 1, min_count = len(cols))
    fan = [prefix + "-El-AHU", prefix + "-El-Exhaust Fan"]
    pump = [prefix + "-El-CHWP", prefix + "-El-HWP"]
    minute["fan_W"] = raw[fan].sum(axis = 1, min_count = 2)
    minute["pump_W"] = raw[pump].sum(axis = 1, min_count = 2)
    minute["Q_chilled_kW"] = raw[prefix + "-Th-Chilled Water"] / 1000
    minute["P_HVAC_equiv_kW"] = (
        minute.Q_chilled_kW / 2.9 + (minute.fan_W + minute.pump_W) / 1000
    )
    flow = [prefix + f"-VAV{i}-DischargeAirflow" for i in [1, 2, 3]]
    minute["flow_m3s"] = raw[flow].sum(axis = 1, min_count = 3)

    # retain hourly means only when at least 45 minutes are available
    hour = minute.resample("h").mean()
    counts = minute.resample("h").count()
    for c in hour:
        hour.loc[counts[c] < 45, c] = np.nan
        hour["n_valid_" + c] = counts[c]

    # CEA reports an interval state. Preserve both the hourly mean and
    # end-of-hour air temperature as distinct observation targets.
    hour["T_air_end_C"] = minute.T_air_C.resample("h").apply(
        lambda x: x.iloc[-5:].mean() if x.iloc[-5:].count() >= 4 else np.nan)
    report = dict(
        rows = len(raw), columns = len(raw.columns),
        duplicate_timestamps = int(raw.index.duplicated().sum()),
        start = str(raw.index.min()), end = str(raw.index.max()),
        selected_missing_minutes = minute.isna().sum().to_dict(),
        negative_chilled_below_50W = int((minute.Q_chilled_kW < -.05).sum()),
        minimum_valid_minutes_per_hour = 45,
        time_basis = "PDT (UTC-07:00), interval start",
    )
    return hour, minute, report


# ----------------------------------------------------------------------- #
# transpose EPW irradiance onto IDF surfaces using the experimental clock
def solar_forcing(fp_src, dates, geom):

    import numpy as np
    import pandas as pd
    import pvlib

    # set the paths
    fp_epw = fp_src / "US_Berkeley_20210913.epw"

    # align weather and solar position with the measurement clock
    epw = pd.read_csv(fp_epw, skiprows = 8, header = None)
    epw.index = pd.date_range("2021-01-01", periods = len(epw), freq = "h")
    e = epw.reindex(dates)
    times = dates.tz_localize("America/Los_Angeles")
    times += pd.Timedelta(minutes = 30)
    position = pvlib.solarposition.get_solarposition(times, 37.72, -122.22)
    zenith = position.apparent_zenith.to_numpy()
    azimuth = position.azimuth.to_numpy()

    # accumulate transmitted and absorbed irradiance over all surfaces
    solar = np.zeros(len(dates))
    surface_audit = []
    surfaces = ([(s, True) for s in geom["windows"]]
                + [(s, False) for s in geom["opaque"]])
    for surface, glazing in surfaces:
        n = np.array(surface["normal"])
        tilt = np.degrees(np.arccos(np.clip(n[2], -1, 1)))
        bearing = np.degrees(np.arctan2(n[0], n[1])) % 360
        poa = pvlib.irradiance.get_total_irradiance(
            tilt, bearing, zenith, azimuth,
            e[14].to_numpy(), e[13].to_numpy(), e[15].to_numpy(),
            albedo = .2, model = "isotropic")["poa_global"]
        poa = np.maximum(poa, 0)
        coefficient = (surface["shgc"] if glazing
                       else surface["alpha"] * surface["U"] * .04)
        solar += poa * surface["area"] * coefficient
        surface_audit.append(dict(
            name = surface["name"], area = surface["area"], U = surface["U"],
            tilt = tilt, azimuth = bearing, solar_coefficient = coefficient,
        ))
    weather = pd.DataFrame(dict(
        T_epw_C = e[6], RH_out_pc = e[8], wind_ms = e[21],
        GHI_Wm2 = e[13], DNI_Wm2 = e[14], DHI_Wm2 = e[15], solar_W = solar,
    ), index = dates)
    return weather, surface_audit


# ----------------------------------------------------------------------- #
# prepare both cells and record geometry and weather alignment
def prepare(fp_src, fp_sbx):

    import numpy as np

    # set the paths
    fp_idf = fp_src / "X1-2021-V8_v2_NoInternalGain.idf"
    fp_quality = fp_sbx / "data_quality.json"
    fp_geometry = fp_sbx / "building_parameters.json"

    # prepare hourly measurements and weather for both cells
    results = {}
    quality = {}
    geometry_out = {}
    for cell in ["a", "b"]:
        fp_csv = fp_sbx / f"hourly_{cell}.csv"
        g = geometry(fp_idf, cell)
        h, minute, audit = read_cell(fp_src, cell, g)
        w, surfaces = solar_forcing(fp_src, h.index, g)
        h = h.join(w)
        h.to_csv(fp_csv, float_format = "%.8f")
        audit["weather_clock_check"] = {
            str(lag): float(np.sqrt(np.nanmean(
                (h.T_epw_C.shift(lag) - h.T_out_C) ** 2
            ))) for lag in [-2, -1, 0, 1, 2]
        }
        audit["epw_vs_recorded_outdoor_rmse_C"] = (
            audit["weather_clock_check"]["0"]
        )
        quality[cell] = audit
        geometry_out[cell] = {k: v for k, v in g.items()
                              if k not in ["windows", "opaque"]}
        geometry_out[cell]["solar_surfaces"] = surfaces
        results[cell] = (h, minute, g)

    # save geometry and data-quality records
    for fp_jsn, record in [(fp_quality, quality),
                           (fp_geometry, geometry_out)]:
        with open(fp_jsn, "w", encoding = "utf-8") as f:
            json.dump(record, f, indent = 2)
    return results


# ----------------------------------------------------------------------- #
# allocate CEA hourly state and exogenous forcing
def make_tsd(day):

    import numpy as np
    from cea.demand.airconditioning_model import convert_rh_to_moisture_content
    from cea.demand.time_series_data import TimeSeriesData, Weather

    # allocate an initial state followed by the simulated hours
    n = len(day) + 1
    weather = Weather(*[np.zeros(8760) for _ in range(5)])
    tsd = TimeSeriesData(weather = weather)
    for prop in fields(tsd):
        obj = getattr(tsd, prop.name)
        for item in fields(obj):
            value = getattr(obj, item.name)
            if isinstance(value, np.ndarray):
                setattr(obj, item.name, np.zeros(n, dtype = value.dtype))

    # The 0th entry stores the observed state immediately before the first
    # simulated hour; later states are never reset from measurements.
    columns = [("T_ext", "T_out_C"), ("rh_ext", "RH_out_pc"),
               ("u_wind", "wind_ms")]
    for key, column in columns:
        getattr(tsd.weather, key)[1:] = day[column]
    tsd.electrical_loads.El[1:] = day.light_W
    tsd.electrical_loads.Ea[1:] = day.plug_W
    # Occupancy simulators are already included in plug loads.
    tsd.occupancy.w_int[:] = 0.
    tsd.moisture.x_ve_inf[1:] = convert_rh_to_moisture_content(
        day.RH_out_pc.to_numpy(), day.T_out_C.to_numpy())
    return tsd


# ----------------------------------------------------------------------- #
# simulate one equivalent thermal zone with native CEA central cooling
class CellModel:

    def __init__(self, geom):

        self.geom = geom
        self.config = SimpleNamespace(
            demand = SimpleNamespace(overheating_warning = False)
        )

    def simulate(self, day, parameters, setpoints = None):

        import numpy as np
        import pandas as pd
        from cea.demand import hourly_procedure_heating_cooling_system_load as procedure

        # prepare the equivalent building and hourly state
        _, _, sm, flow, _, bias, mass_offset = parameters
        g = self.geom
        bpr = make_bpr(g, parameters)
        tsd = make_tsd(day)
        ventilation = tsd.ventilation_mass_flows
        temperature = tsd.rc_model_temperatures
        tsd.solar.I_sol_and_I_rad[1:] = day.solar_W * sm

        # Infiltration is 0.2 ACH, separate from fitted outdoor airflow.
        # Measured airflow and supply temperature are not forcing.
        volume = g["area_m2"] * g["height_m"]
        ventilation.m_ve_inf[1:] = volume * .2 / 3600 * 1.2
        ventilation.m_ve_mech[1:] = flow * 1.2
        temperature.theta_ve_mech[1:] = day.T_out_C
        tsd.moisture.x_ve_mech[1:] = tsd.moisture.x_ve_inf[1:]

        # apply commanded setpoints and the initial observed state
        schedule = (day.T_set_C.to_numpy() if setpoints is None
                    else np.asarray(setpoints))
        if not np.isfinite(schedule).all():
            raise ValueError("Incomplete setpoint forcing")
        temperature.ta_cs_set[1:] = schedule + bias
        initial = float(day.attrs["initial_temperature_C"])
        temperature.T_int[0] = initial
        temperature.theta_m[0] = initial + mass_offset
        temperature.theta_c[0] = initial
        tsd.moisture.x_int[0] = tsd.moisture.x_ve_inf[1]

        # advance the CEA state and collect hourly predictions
        for t in range(1, len(day) + 1):
            procedure.calc_cool_loads_central_ac(bpr, t, tsd, self.config)
        loads = tsd.cooling_loads
        q = -(loads.Qcs_sen_sys[1:] + loads.Qcs_lat_sys[1:]) / 1000
        t = temperature.T_int[1:]
        total_flow = flow + ventilation.m_ve_rec[1:] / 1.2
        if not np.isfinite(np.column_stack([q, t, total_flow])).all():
            raise ValueError("Nonfinite CEA output")
        return pd.DataFrame(dict(
            Q_CEA_kW = q, T_CEA_C = t, predicted_flow_m3s = total_flow,
            effective_setpoint_C = schedule + bias,
        ), index = day.index)


# ----------------------------------------------------------------------- #
# construct CEA equivalent-zone properties using IDF exterior conductances
def make_bpr(geom, parameters):

    cm, hm, _, _, supply, _, _ = parameters
    area = geom["area_m2"]
    rc_model = SimpleNamespace(
        Af = area, Aef = area, Am = 2.5 * area,
        Atot = geom["total_internal_area_m2"], Cm = cm * area * 3600,
        Htr_op = hm * geom["Htr_op_WK"], Htr_w = hm * geom["Htr_w_WK"],
        Hs_ag = 1.,
    )
    hvac = dict(
        class_cs = "CENTRAL_AC", class_hs = "NONE",
        type_cs = "FLEXLAB_equivalent", Qcsmax_Wm2 = 250., convection_cs = 1.,
        Tc_sup_air_ahu_C = supply, Tscs0_ahu_C = 8.5,
        Tc_sup_air_aru_C = supply, Tscs0_aru_C = 8.5,
        dT_Qcs = 0., dTcs_C = 0., type_ctrl = "equivalent",
    )
    return SimpleNamespace(
        name = "FLEXLAB_" + geom["cell"].upper(), rc_model = rc_model,
        envelope = SimpleNamespace(Awin_ag = geom["window_area_m2"],
                                   win_wall = .3),
        geometry = dict(floor_height = geom["height_m"]),
        comfort = dict(RH_min_pc = 0., RH_max_pc = 100.), hvac = hvac,
    )


# ----------------------------------------------------------------------- #
# select one day and initialize its state from preceding observations
def day_frame(hourly, minute, date):

    import numpy as np
    import pandas as pd

    # select a complete day of exogenous forcing
    d = hourly.loc[date].copy()
    if len(d) != 24:
        raise ValueError("Expected complete day")
    forcing = ["T_out_C", "RH_out_pc", "wind_ms", "solar_W",
               "light_W", "plug_W"]
    if not np.isfinite(d[forcing]).all().all():
        raise ValueError(f"Missing exogenous forcing on {date}")

    # Setpoint gaps are filled only from the known control command (not from
    # measured room temperature); all observation gaps remain NaN.
    d["T_set_C"] = d.T_set_C.interpolate(limit_direction = "both")
    end = pd.Timestamp(date) - pd.Timedelta(minutes = 1)
    before = minute.loc[:end, "T_air_C"].tail(5)
    initial = before.mean()
    if not np.isfinite(initial):
        initial = minute.loc[date, "T_air_C"].iloc[:5].mean()
    if not np.isfinite(initial):
        raise ValueError(f"No initial air temperature on {date}")
    d.attrs["initial_temperature_C"] = float(initial)
    return d


# ----------------------------------------------------------------------- #
# fit shared cell parameters using only the three calibration days
def calibrate(model, hourly, minute, dates):

    import numpy as np
    from scipy.optimize import least_squares

    lower = np.array([10., .5, .5, .008, 11.5, -.9, -2.])
    upper = np.array([200., 2., 1.5, .16, 18.5, .15, 2.])
    initial = [60., 1., 1., .05, 15., -.35, 0.]

    # collect observations from calibration days only
    days = [day_frame(hourly, minute, date) for date in dates]
    observed = [d[["Q_chilled_kW", "T_air_end_C"]].to_numpy() for d in days]
    masks = [np.isfinite(y) for y in observed]
    scales = np.array([.6, .5])
    evaluations = 0

    def objective(p):

        nonlocal evaluations
        evaluations += 1
        residual = []
        for d, y, mask in zip(days, observed, masks):
            prediction = model.simulate(d, p)
            values = prediction[["Q_CEA_kW", "T_CEA_C"]].to_numpy()
            residual.extend(((values - y) / scales)[mask])
        # Weak, explicit physical priors prevent a single day's weather or
        # instrument noise from freely redefining the whole envelope.
        residual.extend([.1 * np.log(p[0] / 60), .2 * np.log(p[1]),
                         .2 * np.log(p[2]), .1 * p[6]])
        if evaluations % 150 == 0:
            print(f"Cell {model.geom['cell']}: {evaluations} evaluations",
                  flush = True)
        return np.asarray(residual)

    # fit thermal parameters and estimate fan and pump electricity
    fit = least_squares(objective, initial, bounds = (lower, upper),
                        x_scale = "jac", loss = "soft_l1", max_nfev = 140,
                        ftol = 2e-5, xtol = 2e-5, gtol = 2e-5)
    if not fit.success:
        raise RuntimeError(f"Calibration failed: {fit.message}")
    train = hourly.loc[hourly.index.strftime("%Y-%m-%d").isin(dates)]
    valid = train[["fan_W", "flow_m3s"]].dropna()
    fan_specific = float(
        (valid.fan_W * valid.flow_m3s).sum() / (valid.flow_m3s ** 2).sum()
    )
    pump = float(train.pump_W.mean())
    tolerance = .01 * (upper - lower)
    active = (abs(fit.x - lower) < tolerance) | (
        abs(fit.x - upper) < tolerance
    )
    return dict(
        parameters = dict(zip(PARAMETER_NAMES, fit.x.tolist())),
        parameter_vector = fit.x.tolist(), lower_bounds = lower.tolist(),
        upper_bounds = upper.tolist(), cost = float(fit.cost),
        solver_success = bool(fit.success), solver_message = fit.message,
        evaluations = evaluations, training_days = dates,
        fan_specific_W_per_m3s = fan_specific, pump_W = pump, COP = 2.9,
        active_bounds = [name for name, flag in zip(PARAMETER_NAMES, active)
                         if flag],
    )


# ----------------------------------------------------------------------- #
# convert predicted thermal demand and airflow to equivalent electricity
def add_electricity(prediction, fit):

    p = prediction.copy()
    fan = fit["fan_specific_W_per_m3s"] * p.predicted_flow_m3s
    p["P_CEA_equiv_kW"] = p.Q_CEA_kW / fit["COP"] + (fan + fit["pump_W"]) / 1000
    return p


# ----------------------------------------------------------------------- #
# summarize each target on its own available observations
def error_metrics(observed, predicted):

    import numpy as np

    valid = np.isfinite(observed) & np.isfinite(predicted)
    error = predicted[valid] - observed[valid]
    return {"n": int(valid.sum()), "MAE": float(abs(error).mean()),
            "RMSE": float(np.sqrt((error ** 2).mean())),
            "bias": float(error.mean())}


# ----------------------------------------------------------------------- #
# simulate and export one day with metrics for each observed target
def simulate_day(fp_sbx, cell, date, day, model, fit):

    import pandas as pd

    # set the paths
    fp_csv = fp_sbx / f"baseline_{cell}_{date}.csv"

    # simulate thermal demand and equivalent electricity
    prediction = add_electricity(
        model.simulate(day, fit["parameter_vector"]), fit
    )
    observed = day[["Q_chilled_kW", "P_HVAC_equiv_kW", "T_air_end_C"]]
    result = prediction.join(observed)
    result.to_csv(fp_csv, index_label = "time", float_format = "%.8f")

    # compare each target with its available observations
    split = "holdout" if date == HOLDOUT else "calibration"
    targets = [("Q_chilled_kW", "Q_CEA_kW"),
               ("P_HVAC_equiv_kW", "P_CEA_equiv_kW"),
               ("T_air_end_C", "T_CEA_C")]
    errors = [
        {"cell": cell, "day": date, "split": split, "target": target,
         **error_metrics(day[target], prediction[column])}
        for target, column in targets
    ]

    # collect the publication curves alongside their interval labels
    frame = pd.DataFrame(dict(
        cell = cell.upper(), date = date, split = split,
        hour_start = day.index.hour, hour_end = day.index.hour + 1,
        P_measured_kW = result.P_HVAC_equiv_kW,
        P_CEA_kW = result.P_CEA_equiv_kW,
        T_measured_C = result.T_air_end_C, T_CEA_C = result.T_CEA_C,
    ))
    return frame, errors


# ----------------------------------------------------------------------- #
# parse the document options
def parse_option():

    parser = argparse.ArgumentParser(description = __doc__)
    parser.add_argument("--jnl", default = "ncomms", help = "journal title")
    parser.add_argument("--doc", default = "appendix", help = "document type")
    parser.add_argument("--simulate", action = "store_true",
                        help = argparse.SUPPRESS)
    return parser.parse_args()


# ----------------------------------------------------------------------- #
# entry point
if __name__ == "__main__":

    config = configparser.ConfigParser()
    config.read("config.ini")
    main(config, parse_option())
