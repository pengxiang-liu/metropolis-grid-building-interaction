# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script extracts the utility grid parameters.
"""

import os
import configparser
import argparse

from qgis.core import *
from tqdm import tqdm


# ----------------------------------------------------------------------- #
# main function
def extract_grid(config, args, processing, pqt):

    # get the argument
    city = args.city
    threshold = args.threshold
    # set the path
    fp_ref = os.path.join(config.get("path", "misc"), "architecture", city, 
                          "database", "COMPONENTS", "FEEDSTOCKS", 
                          "FEEDSTOCKS_LIBRARY", "GRID.csv")
    fp_dmd = os.path.join(config.get("path", "misc"), "electric",
                          "database", "country")
    fp_cit = os.path.join(config.get("path", "misc"), "cities.csv")
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_src = os.path.join(fp_dir, "preparation", "geopackage")
    fp_pkg = os.path.join(fp_src, "power.gpkg")
    fp_dmp = os.path.join(fp_dir, "preparation", "parameter")
    fp_out = os.path.join(fp_dmp, "grid.csv")
    for f in [fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    if os.path.exists(fp_out):
        print("Parameters for grid have already been extracted.")
        return
    
    # read the demand-side costs
    cities = pd.read_csv(fp_cit)
    region = cities[cities["city_ascii"] == city]["country/region"].iloc[0]
    country, region = {
        "China": ("China", "mainland china"),
        "Hong Kong": ("China", "hong kong"),
    }.get(region, (region, "national"))
    fn = os.path.join(country.replace(" ", "_"), "demand.csv")
    demand = pd.read_csv(os.path.join(fp_dmd, fn))
    demand = demand[demand["applicable region"] == region].iloc[0]
    cost_dsm = demand["incentive payment (2025 USD/MWh)"]
    cost_cut = demand["load-shedding penalty (2025 USD/MWh)"]

    # read the daily mean grid emission factor and market price
    if not os.path.exists(fp_ref):
        raise FileNotFoundError(
            f"Grid data for {city} not found: {fp_ref}"
        )
    df_ref = pd.read_csv(fp_ref)
    fields = ["GHG_kgCO2MJ", "Opex_var_buy_USD2015kWh"]
    values = df_ref[fields]
    if values.empty or values.isna().any().any():
        raise ValueError(f"Incomplete grid data for {city}: {fp_ref}")
    ci = round(values[fields[0]].mean() * 3.6, 4)  # kg/MJ to t/MWh
    # convert the market price from 2015 USD/kWh to 2025 USD/MWh
    cost_mkt = round(values[fields[1]].mean() * 1000 * 321.943 / 237.017, 4)
    
    # load the overhead line and underground cable layers
    data = []
    count = 0
    for source in ["line", "cable"]:
        uri = fp_pkg + f"|layername={source}"
        vlayer = QgsVectorLayer(uri, "temporary", "ogr")
        if not vlayer.isValid():
            raise ValueError(f"Invalid grid layer: {uri}")
        count += vlayer.featureCount()
        features = vlayer.getFeatures()
        for f in tqdm(features, total = vlayer.featureCount()):
            if float(f["capacity (MW)"]) >= threshold:
                data.append({
                    "uid": f["uid"],  # unique identifier
                    "fuel": "grid",  # national utility grid
                    "capacity (MW)": float(f["capacity (MW)"]),
                    "cost_mkt ($/MWh)": cost_mkt,  # market price
                    "cost_dsm ($/MWh)": cost_dsm,  # demand-side management cost
                    "cost_cut ($/MWh)": cost_cut,  # load-shedding penalty
                    "carbon_intensity (tCO2/MWh)": ci,
                })
    # add utility grid as a backup source
    data.append({
        "uid": "utility_grid",  # unique identifier
        "fuel": "grid",  # national utility grid
        "capacity (MW)": 1e6,  # assumed very large capacity
        "cost_mkt ($/MWh)": cost_mkt * 1.5,  # market price
        "cost_dsm ($/MWh)": cost_dsm,  # demand-side management cost
        "cost_cut ($/MWh)": cost_cut,  # load-shedding penalty
        "carbon_intensity (tCO2/MWh)": ci,  # carbon intensity
    })
    # convert the data into a dataframe and store as csv file
    fields = ["uid", "fuel", "capacity (MW)", "cost_mkt ($/MWh)",
              "cost_dsm ($/MWh)", "cost_cut ($/MWh)",
              "carbon_intensity (tCO2/MWh)"]
    df = pd.DataFrame(data, columns = fields)
    df.to_csv(fp_out, index = True)


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = "Hong_Kong",
                        help = "city name")
    parser.add_argument("--threshold", type = float, default = 20,
                        help = "minimum capacity threshold (MW)")
    
    # parse the arguments and return
    args = parser.parse_args()
    return args


# ----------------------------------------------------------------------- #
# entry point
if __name__ == "__main__":

    # read the configuration file
    config = configparser.ConfigParser()
    config.read("config.ini")
    # parse the command line arguments
    args = parse_option(config)

    # modify system path
    import sys
    sys.path.append(config.get("qgis", "sys_plugins"))
    sys.path.append(config.get("qgis", "usr_plugins"))
    sys.path.append(os.path.join(config.get("path", "src"), "module"))
    from pyqgistool import shutdown_qgis
    
    # set temporary folder to store the intermediate files
    for v in ["TMP", "TEMP", "TMPDIR"]:
        os.environ[v] = config.get("qgis", "temp_dir")

    # set path to qgis install location
    QgsApplication.setPrefixPath(config.get("qgis", "app"), True)
    # create a reference to the QgsApplication without the GUI.
    qgis_app = QgsApplication([], False)
    try:
        # load providers
        qgis_app.initQgis()

        # load processing framework
        import processing
        from processing.core.Processing import Processing
        Processing.initialize()

        # import pyqgistool module
        import pyqgistool as pqt
        # import pandas after QGIS initialization
        import pandas as pd

        # main function
        extract_grid(config, args, processing, pqt)
    finally:
        shutdown_qgis(qgis_app)
