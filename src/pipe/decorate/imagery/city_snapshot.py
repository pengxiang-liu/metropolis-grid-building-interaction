# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script is used to export the heatmap and satellite images of city
center for visualization.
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
# snapshot city center
def snapshot_city_center(config, args, processing, pqt):

    # get the arguments
    city = args.city
    buffer = args.buffer
    n_breaks = args.n_breaks
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_tmp = os.path.join(config.get("path", ".tmp"), "trash",
                          next(tempfile._get_candidate_names()))
    fp_shp = os.path.join(fp_tmp, "building_footprint")
    fp_pre = os.path.join(fp_dir, "preparation")
    fp_ctr = os.path.join(fp_pre, "geopackage", "center.gpkg")
    fp_dec = os.path.join(fp_dir, "decoration")
    fp_bld = os.path.join(fp_dec, "geodata", "building.gpkg")
    fp_dmp = os.path.join(fp_dec, "imagery", "snapshot")
    for f in [fp_tmp, fp_shp, fp_dmp]:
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

    # clip the building within the buffer range of city center
    fp_prj = os.path.join(fp_tmp, "location_projected.gpkg")
    processing.run("native:reprojectlayer", {
        'INPUT': fp_mer,
        'TARGET_CRS':QgsCoordinateReferenceSystem('EPSG:3857'),
        'OUTPUT': fp_prj
    })
    fp_buf = os.path.join(fp_tmp, "location_buffered.gpkg")
    processing.run("native:buffer", {
        'INPUT': fp_prj,
        'DISTANCE': int(buffer),
        'SEGMENTS': 5,
        'END_CAP_STYLE': 0,
        'JOIN_STYLE': 0,
        'MITER_LIMIT': 2,
        'DISSOLVE': False,
        'OUTPUT': fp_buf
    })
    fp_box = os.path.join(fp_tmp, "location_bounding_box.gpkg")
    processing.run("native:boundingboxes", {
        'INPUT': fp_buf, 'OUTPUT': fp_box
    })
    fp_clp = os.path.join(fp_tmp, "building_clipped.gpkg")
    processing.run("native:clip", {
        'INPUT': fp_bld,
        'OVERLAY': fp_box,
        'OUTPUT': fp_clp
    })
    fp_int = os.path.join(fp_tmp, "building_intersected.gpkg")
    processing.run("native:intersection", {
        'INPUT': fp_clp,
        'OVERLAY': fp_box,
        'OUTPUT': fp_int
    })

    # initialize the information
    info = {}
    layer_box = QgsVectorLayer(fp_box, "temporary", "ogr")
    for f in layer_box.getFeatures():
        info[f["name"]] = {}
        info[f["name"]]["extent"] = f.geometry().boundingBox()
        for n in ["layers", "colors"]:
            info[f["name"]][n] = []
    
    # classify the flexibility
    layer_clp = QgsVectorLayer(fp_clp, "temporary", "ogr")
    qcm = QgsClassificationJenks()
    cla = qcm.classesV2(layer_clp, "grid_flex", n_breaks)[0]
    bnd = [[i.lowerBound(), i.upperBound()] for i in cla]

    # discrete colormap
    colormap = plt.get_cmap("viridis")
    colors = [colormap(i) for i in np.linspace(0, 1, len(bnd))]
    rgb_colors = [tuple(int(c * 255) for c in color[:3]) 
                  for color in colors]

    # export the images of individual buildings
    layer_int = QgsVectorLayer(fp_int, "temporary", "ogr")
    for f in tqdm(layer_int.getFeatures(), total = layer_int.featureCount()):
        fp = os.path.join(fp_shp, f["name"], f"{f['uid']}.png")
        if not os.path.exists(os.path.dirname(fp)):
            os.makedirs(os.path.dirname(fp))
        # filter by jenks natural breaks
        in_break = False
        for n, b in enumerate(bnd):
            if f["grid_flex"] >= b[0] and f["grid_flex"] <= b[1]:
                in_break = True
                break
        if not in_break:
            raise ValueError("Value out of range of jenks natural breaks.")
        attr = [{"uid": f["uid"], "cbd": f["name"], "rgb": rgb_colors[n],
                 "val": f["grid_flex"]}]
        geom = [f.geometry()]
        lyr = pqt.create_layer_from_attr_geom(attr, geom)
        info[f["name"]]["layers"].append(lyr)
        info[f["name"]]["colors"].append(rgb_colors[n])
    
    # export footprint images
    for cbd in info.keys():
        fp_out = os.path.join(fp_dmp, f"{cbd}_footprint.png")
        pqt.layer_to_image(
            layer = info[cbd]["layers"],
            output_path = fp_out,
            w = 800,
            h = 800,
            extent = info[cbd]["extent"],
            s = 1.0,
            fill_color = info[cbd]["colors"],
            outline_color = info[cbd]["colors"],
            outline_width = [0.1 for _ in info[cbd]["colors"]],
            marker_color = info[cbd]["colors"],
            marker_size = [2 for _ in info[cbd]["colors"]]
        )
    
    # export satellite images
    for cbd in info.keys():
        fp_out = os.path.join(fp_dmp, f"{cbd}_satellite.png")
        pqt.export_basemap(
            output_path = fp_out,
            extent = info[cbd]["extent"],
            basemap = "ESRI Satellite",
            w = 800,
            h = 800,
            s = 1.0
        )


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = "Hong_Kong",
                        help = "city name")
    parser.add_argument("--buffer", type = int, default = 1000,
                        help = "buffer distance (in meter)")
    parser.add_argument("--n_breaks", type = int, default = 20,
                        help = "number of breaks for jenks natural breaks")
    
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
    import matplotlib.pyplot as plt

    # main function
    snapshot_city_center(config, args, processing, pqt)

    # remove the provider and layer registries from memory
    qgis_app.exitQgis()