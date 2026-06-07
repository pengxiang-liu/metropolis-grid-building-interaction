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
    fp_car = os.path.join(config.get("path", "misc"), "power", 
                          "carbon.xlsx")
    fp_cit = os.path.join(config.get("path", "misc"), "cities.csv")
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_src = os.path.join(fp_dir, "preparation", "geopackage")
    fp_pkg = os.path.join(fp_src, "power.gpkg|layername=line")
    fp_dmp = os.path.join(fp_dir, "preparation", "parameter")
    fp_out = os.path.join(fp_dmp, "grid.csv")
    for f in [fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    if os.path.exists(fp_out):
        print("Parameters for grid have already been extracted.")
        return
    
    # get the country/region information of the city
    df_cit = pd.read_csv(fp_cit)
    cr = df_cit[df_cit["city_ascii"] == city]["country/region"].iloc[0]
    # read the carbon intensity data
    df_car = pd.read_excel(fp_car)
    ci = df_car[df_car["Region"] == cr]["Carbon Intensity"].values[0]
    ci = float(ci.split(" ")[0]) / 1e3  # gCO2eq/kWh to tCO2/MWh
    
    # load the grid layer
    data = []
    vlayer = QgsVectorLayer(fp_pkg, "temporary", "ogr")
    if vlayer.featureCount() != 0:
        for f in tqdm(vlayer.getFeatures(), total = vlayer.featureCount()):
            if float(f["capacity (MW)"]) >= threshold:
                data.append({
                    "uid": f["uid"],  # unique identifier
                    "fuel": "grid",  # national utility grid
                    "capacity (MW)": float(f["capacity (MW)"]) * float(f["circuit"]),  # capacity in MW
                    "cost ($/MWh)": 1e3,  # assumed high cost to discourage usage
                    "carbon_intensity (tCO2/MWh)": ci,  # carbon intensity
                })
    else:
        data.append({
            "uid": "utility_grid",  # unique identifier
            "fuel": "grid",  # national utility grid
            "capacity (MW)": 1e6,  # assumed very large capacity
            "cost ($/MWh)": 1e3,  # assumed high cost to discourage usage
            "carbon_intensity (tCO2/MWh)": ci,  # carbon intensity
        })
    # convert the data into a dataframe and store as csv file
    df = pd.DataFrame(data)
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
    
    # set temporary folder to store the intermediate files
    for v in ["TMP", "TEMP", "TMPDIR"]:
        os.environ[v] = config.get("qgis", "temp_dir")

    # set path to qgis install location
    QgsApplication.setPrefixPath(config.get("qgis", "app"), True)
    # create a reference to the QgsApplication without the GUI.
    qgis_app = QgsApplication([], False)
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

    # remove the provider and layer registries from memory
    qgis_app.exitQgis()