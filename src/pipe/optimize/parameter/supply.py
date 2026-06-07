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
import datetime
import json
import numpy as np
import pandas as pd


# ----------------------------------------------------------------------- #
# define equipment
class define_equipment(object):

    def __init__(self, config, args, settings):

        # case-specific settings
        self.factor = settings["factor"]
        self.timing = settings["timing"]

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
        # load the dataframe
        self.tg = pd.read_csv(fp, index_col = 0)
        self.n_tg = len(self.tg)
    
    def set_renewables(self, config, args):
        
        # set the path
        fp_dir = os.path.join(config.get("path", "data"), args.city)
        fp_ren = os.path.join(fp_dir, "preparation", "renewable")
        fp_opv = os.path.join(fp_ren, "output_of_pv.csv")
        fp_owt = os.path.join(fp_ren, "output_of_wt.csv")
        fp_dmd = os.path.join(fp_dir, "estimation", "distillation", 
                              "aggregated", "GRID_indexed_by_time.csv")
        
        # load the dataframes
        df_opv = pd.read_csv(fp_opv, index_col = 0)
        df_owt = pd.read_csv(fp_owt, index_col = 0)
        df_dmd = pd.read_csv(fp_dmd, index_col = 0)
        
        # calculate the ratio of wind/solar
        ratio = np.array([0.7, 0.3])
        
        # specify the renewable capacity for penetration ratio of 25%
        total_dmd = df_dmd["baseline (MWh)"].sum()
        total_owt = df_owt["output (p.u.)"].sum() * ratio[0]
        total_opv = df_opv["output (p.u.)"].sum() * ratio[1]
        renewable_capacity = total_dmd * 0.25 / (total_owt + total_opv) * self.factor
        
        # wind turbine
        self.wt = pd.DataFrame({
            "capacity (MW)": [renewable_capacity * ratio[0]],
        })
        self.n_wt = len(self.wt)
        # photovoltaic
        self.pv = pd.DataFrame({
            "capacity (MW)": [renewable_capacity * ratio[1]],
        })
        self.n_pv = len(self.pv)
    
    def set_utility_grid(self, config, args):
        # set the path
        fp_dir = os.path.join(config.get("path", "data"), args.city)
        fp_csv = os.path.join(fp_dir, "preparation", "parameter",
                              "grid.csv")
        # set the parameter
        self.ug = pd.read_csv(fp_csv, index_col = 0)
        self.n_ug = len(self.ug)
    
    def set_energy_storage(self, config, args):
        # 20% of the renewable's capacity
        capacity = 0
        capacity += self.pv["capacity (MW)"].values[0] * 0.2
        capacity += self.wt["capacity (MW)"].values[0] * 0.2
        self.es = pd.DataFrame({
            "capacity (MWh)": [capacity],  # capacity
            "c_rate (p.u.)": [0.25],  # four hours to fully charge/discharge
            "power (MW)":  [capacity * 0.25],  # power of charge/discharge
            "initial_soc (p.u.)": [0.5],  # initial state of charge
        })
        self.n_es = len(self.es)


# ----------------------------------------------------------------------- #
# define timetable
class define_timetable(object):

    def __init__(self, config, args, settings):

        # case-specific settings
        self.factor = settings["factor"]
        self.timing = settings["timing"]

        # timetable settings
        self.set_wt_output(config, args)
        self.set_pv_output(config, args)
    
    def set_wt_output(self, config, args):
        self.timetable_wt = self.extract_output(config, args, "wt")
    
    def set_pv_output(self, config, args):
        self.timetable_pv = self.extract_output(config, args, "pv")

    def extract_output(self, config, args, name):
        # set the path
        fp = os.path.join(
            config.get("path", "data"), args.city, "preparation", 
            "renewable", f"output_of_{name}.csv"
        )
        # load the dataframe
        df = pd.read_csv(fp, index_col = 0)
        # change the index to datetime and replace the year
        df.index = [i.to_pydatetime().replace(year = 2025)
                    for i in pd.to_datetime(df.index).tz_localize(None)]
        # select the index
        selected = []
        current_time = self.timing[0]
        while current_time < self.timing[1]:
            selected.append(current_time)
            current_time += datetime.timedelta(hours = 1)
        # reset the index
        df_new = df.loc[selected].reset_index(drop = True)
        # return
        return df_new


# ----------------------------------------------------------------------- #
# supply side parameters
class para_supply_side(define_equipment, define_timetable):

    def __init__(self, config, args, settings):

        # equipment and timetable parameters
        define_equipment.__init__(self, config, args, settings)
        define_timetable.__init__(self, config, args, settings)

        # other attributes
        self.big_M = 1e6
        self.duration = settings["timing"][1] - settings["timing"][0]
        self.n_hour = int((self.duration).total_seconds() / 3600)