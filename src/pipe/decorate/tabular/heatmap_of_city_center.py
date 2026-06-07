# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2025, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script evaluates the heatmap of city center, which can compare the 
flexibility in urban and suburban areas.
"""

import os
import sys
import configparser
import argparse
import tempfile
import numpy as np

from tqdm import tqdm
from qgis.core import *
from qgis.PyQt.QtCore import QMetaType


# ----------------------------------------------------------------------- #
# export the heatmap of city center
def export_heatmap_of_city_center(config, args, processing, pqt):

    # get the arguments
    city = args.city
    n_step = args.n_step
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_tmp = os.path.join(config.get("path", ".tmp"), "trash",
                          next(tempfile._get_candidate_names()))
    fp_ctr = os.path.join(fp_dir, "preparation", "geopackage", "center.gpkg")
    fp_dec = os.path.join(fp_dir, "decoration")
    fp_map = os.path.join(fp_dec, "geodata", "heatmap.gpkg")
    fp_dmp = os.path.join(fp_dec, "tabular")
    fp_out = os.path.join(fp_dmp, "heatmap_of_city_center.csv")
    for f in [fp_tmp, fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    
    # merge the center layers
    layers = []
    layer_ctr = QgsVectorLayer(fp_ctr, "temporary", "ogr")
    layer_sub = layer_ctr.dataProvider().subLayers()
    for s in layer_sub:
        layer_name = s.split('!!::!!')[1]
        layers.append(f"{fp_ctr}|layername={layer_name}")
    fp_mer = os.path.join(fp_tmp, "center_merged.gpkg")
    processing.run("native:mergevectorlayers", {
        'LAYERS': layers,
        'CRS': None,
        'OUTPUT': fp_mer
    })

    # intersect the center with the fishnet
    fp_int = os.path.join(fp_tmp, "center_intersect.gpkg")
    processing.run("native:intersection", {
        'INPUT': fp_mer,
        'OVERLAY': fp_map,
        'INPUT_FIELDS': [],
        'OVERLAY_FIELDS': [],
        'OVERLAY_FIELDS_PREFIX': '',
        'OUTPUT': fp_int,
        'GRID_SIZE': None
    })

    # load the data
    layer_map = QgsVectorLayer(fp_map, "temporary", "ogr")
    layer_int = QgsVectorLayer(fp_int, "temporary", "ogr")

    # get the data of flexibility map
    flex_map = {}
    for f in layer_map.getFeatures():
        row = int(f["row_index"])
        col = int(f["col_index"])
        flex_map[(row, col)] = f["grid_flex"]
    
    # get the peak center
    peak_ctr = []
    for f in layer_int.getFeatures():
        row, col = int(f["row_index"]), int(f["col_index"])
        ind, val = None, -1
        for i in np.arange(row - 3, row + 3 + 1):
            for j in np.arange(col - 3, col + 3 + 1):
                if (i, j) in flex_map:
                    if flex_map[(i, j)] > val:
                        ind, val = (i, j), flex_map[(i, j)]
        if ind is not None:
            peak_ctr.append({
                "row_index": ind[0], "col_index": ind[1], 
                "name": f["name"], "flex": val
            })

    # ring average
    ring_avg = []
    for f in peak_ctr:
        row, col = int(f["row_index"]), int(f["col_index"])
        temp = {"name": f["name"]}
        for n in range(n_step):
            flex_tmp = []
            row_lb, row_ub = row - n, row + n + 1
            col_lb, col_ub = col - n, col + n + 1
            for i in np.arange(row_lb, row_ub):
                for j in np.arange(col_lb, col_ub):
                    if i in [row_lb, row_ub] or j in [col_lb, col_ub]:
                        if (i, j) in flex_map:
                            if flex_map[(i, j)] != 0:
                                flex_tmp.append(flex_map[(i, j)])
            temp[f"R{n + 1}"] = np.mean(flex_tmp)
        v_min = min([temp[f"R{n + 1}"] for n in range(n_step)])
        v_max = max([temp[f"R{n + 1}"] for n in range(n_step)])
        v_avg = np.mean([temp[f"R{n + 2}"] for n in range(n_step - 1)])
        temp["v_max"] = v_max
        temp["v_min"] = v_min
        temp["v_avg"] = v_avg
        temp["ratio"] = v_max / v_avg if v_avg != 0 else -1
        ring_avg.append(temp)
    
    # convert to dataframe
    df = pd.DataFrame(ring_avg)
    df = df.round(4)
    df.to_csv(fp_out, index = True, encoding = "utf-8-sig")


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = "Hong_Kong",
                        help = "city")
    parser.add_argument("--max_shape", type = int, default = 250,
                        help = "maximum value of fishnet's shape")
    parser.add_argument("--n_step", type = int, default = 5,
                        help = "number of steps for peak analysis")
    parser.add_argument("--preferences", type = str, nargs = "+",
                        default = ["baseline", "efficient", "wasteful"],
                        help = "operating modes")
    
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
    export_heatmap_of_city_center(config, args, processing, pqt)

    # remove the provider and layer registries from memory
    qgis_app.exitQgis()