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
        self.set_load_params(config, args)
    
    def set_load_params(self, config, args):
        self.ld = pd.DataFrame({
            "penalty": [1e3],  # penalty for load shedding
        })
        self.n_ld = len(self.ld)


# ----------------------------------------------------------------------- #
# define timetable
class define_timetable(object):

    def __init__(self, config, args, settings):

        # case-specific settings
        self.factor = settings["factor"]
        self.timing = settings["timing"]

        # timetable settings
        self.set_load_demand(config, args)

    def set_load_demand(self, config, args):
        # set the path
        fp_dir = os.path.join(config.get("path", "data"), args.city)
        fp_dmd = os.path.join(fp_dir, "estimation", "distillation", 
                              "aggregated", "GRID_indexed_by_time.csv")

        # load the demand data
        df = pd.read_csv(fp_dmd, index_col = 0)
        # change the index to datetime and replace the year
        df.index = [i.to_pydatetime().replace(year = 2025)
                    for i in pd.to_datetime(df.index).tz_localize(None)]
        # select the index
        selected = []
        current_time = self.timing[0]
        while current_time < self.timing[1]:
            selected.append(current_time)
            current_time += datetime.timedelta(hours = 1)
        # create the load demand
        self.timetable_ld = df.loc[selected].reset_index(drop = True)


# ----------------------------------------------------------------------- #
# demand side parameters
class para_demand_side(define_equipment, define_timetable):

    def __init__(self, config, args, settings):

        # equipment and timetable parameters
        define_equipment.__init__(self, config, args, settings)
        define_timetable.__init__(self, config, args, settings)

        # other attributes
        self.big_M = 1e6
        self.duration = settings["timing"][1] - settings["timing"][0]
        self.n_hour = int((self.duration).total_seconds() / 3600)