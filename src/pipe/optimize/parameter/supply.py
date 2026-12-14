# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script defines the parameter class for the supply side of the system.
"""

import os
import numpy as np
import pandas as pd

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
        self.set_wt_output(config, args)
        self.set_pv_output(config, args)
    
    def set_wt_output(self, config, args):
        self.timetable_wt = self.extract_output(config, args, "wt")
    
    def set_pv_output(self, config, args):
        self.timetable_pv = self.extract_output(config, args, "pv")

    def extract_output(self, config, args, name):
        df = read_uncertainty(config, args, name)
        column = df.columns[self.scenario[1] - 1]
        return df[[column]].rename(
            columns = {column: "output (p.u.)"}).rename_axis(None)


# ----------------------------------------------------------------------- #
# define equipment
class define_equipment(object):

    def __init__(self, config, args, bench, scale):

        # case-specific settings
        self.bench = bench
        self.scale = scale
        # equipment settings
        self.set_thermal_generator(config, args)
        self.set_renewables(config, args)
        self.set_utility_grid(config, args)
        self.set_energy_storage(config, args)

    def set_thermal_generator(self, config, args):
        # set the path
        fp = os.path.join(
            config.get("path", "data"), args.city, "preparation", 
            "parameter", "generator.csv"
        )
        tg = pd.read_csv(fp, index_col = 0)
        # select eligible units
        keep = pd.Series(True, index = tg.index)
        if args.city in ("Hong_Kong", "Singapore"):
            keep = tg["inside"].eq(True)
        # retaining at most the two smallest nuclear units.
        nuclear = tg.loc[keep & tg["fuel"].eq("nuclear")]
        offline = nuclear.sort_values(["capacity (MW)", "uid"]).index[2:]
        keep.loc[offline] = False
        # update the thermal generator parameter
        self.tg = tg.loc[keep].copy()

        # scale the capacity and start-up/shut-down costs
        for k in ["capacity (MW)", "cost_su ($)", "cost_sd ($)"]:
            self.tg[k] = self.tg[k] * self.tg["availability"]
        self.n_tg = len(self.tg)
    
    def set_renewables(self, config, args):

        # get the arguments
        city = args.city
        pen_basis = args.pen_basis
        # set the path
        fp_dir = os.path.join(config.get("path", "data"), args.city)
        fp_est = os.path.join(fp_dir, "estimation")
        fp_dmd = os.path.join(fp_est, "aggregation", "timeline")
        fp_cit = os.path.join(config.get("path", "misc"), "cities.csv")
        fp_ref = os.path.join(config.get("path", "misc"), "electric", 
                              "database", "country")

        # calculate the total annual GRID load
        files = sorted(f for f in os.listdir(fp_dmd) if f.endswith(".csv"))
        total = 0
        for f in files:
            fp = os.path.join(fp_dmd, f)
            df = pd.read_csv(fp, index_col = 0)
            total += df["GRID_typical (MWh)"].to_numpy(dtype = float).sum()
        assert total > 0, f"Total annual GRID load must be positive: {city}"
        
        # calculate the wind/solar ratio from installed capacity
        cities = pd.read_csv(fp_cit)
        region = cities[cities["city_ascii"] == city]["country/region"].iloc[0]
        country, region = {
            "China": ("China", "mainland china"),
            "Hong Kong": ("China", "hong kong"),
        }.get(region, (region, "national"))
        fn = os.path.join(country.replace(" ", "_"), "renewables.csv")
        df = pd.read_csv(os.path.join(fp_ref, fn), index_col = 0)
        df = df[df["applicable region"] == region].set_index("type")
        ratio = df.loc[["wind", "photovoltaic"], "installation capacity (MW)"]
        ratio = ratio.to_numpy(dtype = float)
        if not np.isfinite(ratio).all() or (ratio < 0).any() or ratio.sum() <= 0:
            raise ValueError(f"Invalid renewable capacities: {city}")
        ratio = ratio / ratio.sum()
        
        # fix renewable capacity at the penetration basis under typical conditions
        total_owt = read_uncertainty(config, args, "wt")["TMY"].sum() * ratio[0]
        total_opv = read_uncertainty(config, args, "pv")["TMY"].sum() * ratio[1]
        if total_owt + total_opv <= 0:
            raise ValueError("Annual renewable output must be positive.")
        capacity = total * pen_basis / (total_owt + total_opv) * self.scale
        
        # wind turbine
        self.wt = pd.DataFrame({
            "capacity (MW)": [round(capacity * ratio[0], 2)],
        })
        self.n_wt = len(self.wt)
        # photovoltaic
        self.pv = pd.DataFrame({
            "capacity (MW)": [round(capacity * ratio[1], 2)],
        })
        self.n_pv = len(self.pv)
    
    def set_utility_grid(self, config, args):
        # set the path
        fp_dir = os.path.join(config.get("path", "data"), args.city)
        fp_csv = os.path.join(fp_dir, "preparation", "parameter",
                              "grid.csv")
        # set the parameter
        self.ug = pd.read_csv(fp_csv, index_col = 0)
        self.ug["cost_import ($/MWh)"] = self.ug["cost_mkt ($/MWh)"] * 1.0
        self.ug["cost_export ($/MWh)"] = self.ug["cost_mkt ($/MWh)"] * 0.8
        self.n_ug = len(self.ug)
    
    def set_energy_storage(self, config, args):
        # 20% of the renewable's capacity
        capacity = 0
        capacity += self.pv["capacity (MW)"].values[0] * 0.1
        capacity += self.wt["capacity (MW)"].values[0] * 0.1
        self.es = pd.DataFrame({
            "capacity (MWh)": [capacity],  # capacity
            "c_rate (p.u.)": [0.25],  # four hours to fully charge/discharge
            "power (MW)":  [capacity * 0.25],  # power of charge/discharge
            "initial_soc (p.u.)": [0.5],  # initial state of charge
        })
        self.n_es = len(self.es)


# ----------------------------------------------------------------------- #
# supply side parameters
class para_supply_side(define_equipment, define_timetable):

    def __init__(self, config, args, scenario, bench, scale):

        # equipment and timetable parameters
        define_timetable.__init__(self, config, args, scenario, bench, scale)
        define_equipment.__init__(self, config, args, bench, scale)

        # other attributes
        self.big_M = 1e6
        self.startup_advance = 3  # starts available ahead of the annual schedule
        self.carbon_price = 100.0  # carbon price ($/tCO2)
