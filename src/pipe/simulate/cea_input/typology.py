# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script creates the typology of the zone.
"""

import os
import re
import configparser
import argparse
import sys
import json

from qgis.core import *
from qgis.PyQt.QtCore import QMetaType


# ----------------------------------------------------------------------- #
# create typology
def create_typology(config, args):

    # get the arguments
    city, mode, uid = args.city, args.mode, args.uid
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_jsn = os.path.join(fp_dir, "annotation", "parameters.json")
    fp_dat = os.path.join(fp_dir, "preparation", "dataset", "sampled")
    fp_lyr = os.path.join(fp_dir, "preparation", "geopackage")
    fp_pkg = os.path.join(fp_lyr, "complex.gpkg|layername=building_crs4326")
    fp_dmp = os.path.join(fp_dir, "simulation", mode, uid)
    fp_out = os.path.join(fp_dmp, "geodata", "typology", "typology.csv")
    if not os.path.exists(os.path.dirname(fp_out)):
        os.makedirs(os.path.dirname(fp_out))
    
    # load the json file
    with open(fp_jsn, "r") as f:
        para = json.load(f)
    cy = para[uid]["construction_year"]
    ut = para[uid]["use_type"]
    cy_match = re.match(r'(.*) \((.*)\)', cy).groups()
    ut_match = re.match(r'(.*) \((.*)\)', ut).groups()

    # get the info of uid's district and fid
    data = {}
    for n in ["train", "valid"]:
        with open(os.path.join(fp_dat, n + ".json"), "r") as f:
            data.update(json.load(f))
    if uid not in data.keys():
        raise ValueError(f"uid {uid} not found in the dataset!")
    # get the features of given uid
    vlayer = QgsVectorLayer(fp_pkg, "temporary", "ogr")
    f_uid = vlayer.getFeature(int(data[uid]["fid"]))
    if not f_uid.attributeMap()["uid"] == uid:
        raise ValueError(f"uid {uid} not found in the layer!")
    
    # create the sheet
    data = []
    for f in [f_uid]:
        row = {}
        row["Name"] = uid
        row["STANDARD"] = cy_match[0]
        row["YEAR"] = cy_match[1].translate(str.maketrans({"~": "", "#": "", "s": ""}))
        row["1ST_USE"] = ut_match[0].upper()
        row["1ST_USE_R"] = 1
        row["2ND_USE"] = "NONE"
        row["2ND_USE_R"] = 0
        row["3RD_USE"] = "NONE"
        row["3RD_USE_R"] = 0
        row["REFERENCE"] = "User - Input"
        data.append(row)

    # save the data
    df = pd.DataFrame(data)
    df.to_csv(fp_out, index = False)


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = "Hong_Kong",
                        help = "city")
    parser.add_argument("--mode", type = str, default = "baseline",
                        help = "operating mode")
    parser.add_argument("--uid", type = str, default = "OSM_R3174704",
                        help = "unique identifier")
    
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

    # set path to qgis temporary folder
    for v in ["TMP", "TEMP", "TMPDIR"]:
        os.environ[v] = config.get("qgis", "temp_dir")

    # set path to qgis install location
    QgsApplication.setPrefixPath(config.get("qgis", "app"), True)
    # create a reference to the QgsApplication without the GUI.
    qgis_app = QgsApplication([], False)
    # load providers
    qgis_app.initQgis()

    # import pandas after QGIS initialization
    import pandas as pd

    # main function
    create_typology(config, args)

    # remove the provider and layer registries from memory
    qgis_app.exitQgis()