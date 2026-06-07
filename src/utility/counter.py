# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script counts the number of buildings in the project.
"""

import os
import configparser
import pandas as pd


# ----------------------------------------------------------------------- #
# script entry point
if __name__ == "__main__":

    # load the configuration file
    config = configparser.ConfigParser()
    config.read("config.ini")

    fp_cit = os.path.join(config.get("path", "misc"), "cities.csv")
    df_cit = pd.read_csv(fp_cit)
    total_buildings = 0
    for city in df_cit["city_ascii"]:
        fp = os.path.join(config.get("path", "data"), city, 
                          "preparation", "parameter", "building.csv")
        df = pd.read_csv(fp, dtype = str)
        print(f"{city}: {len(df)} buildings")
        total_buildings += len(df)
    print(f"Total: {total_buildings} buildings")