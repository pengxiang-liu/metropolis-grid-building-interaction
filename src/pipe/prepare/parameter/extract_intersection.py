# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script extracts the intersection parameters.
"""

import os
import configparser
import argparse

from qgis.core import *
from tqdm import tqdm


# ----------------------------------------------------------------------- #
# main function
def extract_intersection(config, args, processing, pqt):

    # get the argument
    city = args.city
    hv = f"{args.spacing}x{args.spacing}"
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_src = os.path.join(fp_dir, "preparation", "geopackage")
    fp_bld = os.path.join(fp_src, "complex.gpkg|layername=building_crs4326")
    fp_bnd = os.path.join(fp_dir, "collection", "boundary")
    fp_net = os.path.join(fp_bnd, "fishnet", f"fishnet_{hv}_crs4326.gpkg")
    fp_dmp = os.path.join(fp_dir, "preparation", "parameter")
    fp_csv = os.path.join(fp_dmp, "fishnet.csv")
    fp_out = os.path.join(fp_dmp, "intersection.csv")
    for f in [fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    if os.path.exists(fp_out):
        print("Parameters for intersection have already been extracted.")
        return
    
    # load the zone neighbor data
    df_csv = pd.read_csv(fp_csv, index_col = 0)
    neighbors = {}
    for _, row in df_csv.iterrows():
        if not pd.isna(row["neighbor_ids"]):
            neighbors[row["zone_id"]] = row["neighbor_ids"].split("|")
        else:
            neighbors[row["zone_id"]] = []
    
    # get zone-geometry mapping
    layer_net = QgsVectorLayer(fp_net, "temporary", "ogr")
    zone_geometry = {}
    for f in layer_net.getFeatures():
        zone_geometry[f["zone_id"]] = f.geometry()
    
    # find the intersecting zones for each building
    data = []
    layer_bld = QgsVectorLayer(fp_bld, "temporary", "ogr")
    for f in tqdm(layer_bld.getFeatures(), total = layer_bld.featureCount()):
        attr, geom = f.attributeMap(), f.geometry()
        intersection = [attr["zone_id"]]
        assert zone_geometry[attr["zone_id"]].intersects(geom), "Error!"
        neighbor_ids = neighbors[attr["zone_id"]]
        for neighbor_id in neighbor_ids:
            neighbor_geom = zone_geometry[neighbor_id]
            if geom.intersects(neighbor_geom):
                intersection.append(neighbor_id)
        data.append({
            "uid": attr["uid"], "intersection": "|".join(intersection)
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
    parser.add_argument("--spacing", type = int, default = 1000,
                        help = "H/V spacing of each cell in meters")
    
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
        extract_intersection(config, args, processing, pqt)
    finally:
        shutdown_qgis(qgis_app)
