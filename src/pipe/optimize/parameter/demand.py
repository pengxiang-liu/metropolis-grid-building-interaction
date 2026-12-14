# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script defines the parameter class for the demand-side of the system.
"""

import os
import json
import numpy as np
import pandas as pd

from datetime import datetime
from .uncertainty import read_uncertainty


# ----------------------------------------------------------------------- #
# define timetable
class define_timetable(object):

    def __init__(self, config, args, scenario, bench, scale):

        # case-specific settings
        self.scenario = scenario
        self.bench = bench
        self.scale = scale
        # timetable settings
        self.set_load_demand(config, args)
        self.set_virtual_battery(config, args)

    def set_load_demand(self, config, args):
        # set the path
        fp_dir = os.path.join(config.get("path", "data"), args.city)
        fp_est = os.path.join(fp_dir, "estimation")
        fp_dmd = os.path.join(fp_est, "aggregation", "timeline")

        # load all annual GRID curves for each category
        index = pd.date_range(datetime(2025, 1, 1), datetime(2026, 1, 1),
                              freq = "h", inclusive = "left")
        files = sorted(f for f in os.listdir(fp_dmd) if f.endswith(".csv"))
        if not files:
            raise ValueError(f"No demand curves found: {fp_dmd}")
        column = [f"GRID_{p} (MWh)" for p in args.preferences]
        demand = {p: {} for p in args.preferences}
        for f in files:
            fp = os.path.join(fp_dmd, f)
            df = pd.read_csv(fp, index_col = 0)
            df.index = pd.to_datetime(df.index).tz_localize(None)
            df = df.sort_index()
            values = df[column].to_numpy(dtype = float)
            if not df.index.equals(index) or not np.isfinite(values).all():
                raise ValueError(f"Invalid annual demand curve: {fp}")
            for n, p in enumerate(args.preferences):
                demand[p][os.path.splitext(f)[0]] = values[:, n]
        self.timetable_ld = pd.concat(
            {p: pd.DataFrame(v, index = index) for p, v in demand.items()},
            axis = 1, names = ["preference", "load"]
        )
        residual = read_uncertainty(config, args, "load")
        residual = residual.iloc[:, self.scenario[0] - 1]
        self.timetable_ld = self.timetable_ld.mul(1 + residual, axis = 0)

    def set_virtual_battery(self, config, args):
        if self.bench != "flexible":
            return
        # get the arguments
        city = args.city
        # set the path
        fp_dir = os.path.join(config.get("path", "data"), city)
        fp_est = os.path.join(fp_dir, "estimation", "distillation", "2R1C")

        # load all annual virtual battery curves for each category
        columns = [
            "a_mass", "b_mass", "alpha_air", "d_air", "kappa",
            "T_driven_model", "p_min", "p_max", "active", "terminal"
        ]
        batteries = []
        timetable = {key: {} for key in columns}
        seasons = [("heat", "heating"), ("cool", "cooling")]
        for load in self.timetable_ld["typical"].columns:
            for enduse, season in seasons:
                fp = os.path.join(fp_est, load, season)
                with open(os.path.join(fp, "surrogate.json"), "r") as f:
                    model = json.load(f)
                if not model["battery"]["enabled"]:
                    continue
                values = self.extract_virtual_battery(fp, enduse)
                n = len(batteries)
                batteries.append([load, enduse, model["C_mass"]])
                for key in columns:
                    timetable[key][n] = values[key]
        self.vb = pd.DataFrame(
            batteries, columns = ["load", "enduse", "C_mass"]
        )
        self.n_vb = len(self.vb)
        self.timetable_vb = pd.concat(
            {key: pd.DataFrame(value, index = self.timetable_ld.index)
             for key, value in timetable.items()},
            axis = 1, names = ["parameter", "battery"]
        )

    def extract_virtual_battery(self, fp, enduse):
        df = pd.read_csv(os.path.join(fp, "recon.csv"), index_col = 0)
        df.index = pd.to_datetime(df.index).tz_localize(None)
        columns = ["a_mass", "b_mass", "alpha_air", "d_air",
                   f"kappa_{enduse}", "T_driven_model"]
        values = df[columns].rename(
            columns = {f"kappa_{enduse}": "kappa"}
        )
        values["p_min"] = -df[f"P_{enduse}_reference"]
        values["p_max"] = (
            df[f"k_GRID_{enduse}"] * df[f"Q_{enduse}_max"]
            - df[f"P_{enduse}_reference"]
        )
        values["active"] = 1
        values = values.reindex(self.timetable_ld.index, fill_value = 0)
        active = values["active"].to_numpy(dtype = bool)
        values["terminal"] = active & ~np.roll(active, -1)
        return values


# ----------------------------------------------------------------------- #
# define equipment
class define_equipment(object):

    def __init__(self, config, args, bench, scale):

        # case-specific settings
        self.bench = bench
        self.scale = scale
        # equipment settings
        self.set_operating_cost(config, args)
    
    def set_operating_cost(self, config, args):
        # set the path
        fp_dir = os.path.join(config.get("path", "data"), args.city)
        fp_csv = os.path.join(fp_dir, "preparation", "parameter",
                              "grid.csv")
        df = pd.read_csv(fp_csv, index_col = 0)
        self.ld = pd.DataFrame({
            "cost_dsm ($/MWh)": df.iloc[0]["cost_dsm ($/MWh)"],
            "cost_cut ($/MWh)": df.iloc[0]["cost_cut ($/MWh)"],
        }, index = self.timetable_ld["typical"].columns)
        self.n_ld = len(self.ld)


# ----------------------------------------------------------------------- #
# demand side parameters
class para_demand_side(define_equipment, define_timetable):

    def __init__(self, config, args, scenario, bench, scale):

        # equipment and timetable parameters
        define_timetable.__init__(self, config, args, scenario, bench, scale)
        define_equipment.__init__(self, config, args, bench, scale)

        # other attributes
        self.big_M = 1e6
        self.temperature_band = 2.0
        self.vb_state_tolerance = 1e-5  # thermal deviation tolerance (MWh)
