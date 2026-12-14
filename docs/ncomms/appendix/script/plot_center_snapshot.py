# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script exports the heatmap and satellite images of city centers.
"""

import os
import configparser
import argparse
import cv2 as cv

from tqdm import tqdm
from unidecode import unidecode
from qgis.core import *


# ----------------------------------------------------------------------- #
# take a snapshot of the city center
def main(config, args, processing, pqt):

    # get the arguments
    jnl, doc = args.jnl, args.doc
    h, w = int(args.shape.split('x')[0]), int(args.shape.split('x')[1])
    scaling = args.scaling
    # set the path
    fp_cit = os.path.join(config.get("path", "misc"), "cities.csv")
    fp_dir = os.path.join(config.get("path", "docs"), jnl, doc)
    fp_box = os.path.join(config.get("path", ".tmp"), "sandbox", jnl, doc)
    fp_tmp = os.path.join(fp_box, "center_snapshot")
    fp_dmp = os.path.join(fp_dir, "figure")
    fp_out = os.path.join(fp_dmp, "center_snapshot.png")
    for f in [fp_tmp, fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)

    # process the city data
    df_cit = pd.read_csv(fp_cit)
    for city in tqdm(df_cit["city_ascii"].tolist()):
        process_city(processing, pqt, city, h, w, scaling, fp_dir, fp_tmp)
    
    # collect the results
    data = {}
    for f in os.listdir(fp_tmp):
        if "satellite" in f:
            temp = f.split(" (satellite)")[0]
            city, name = temp.split("@")
            if city not in data:
                data[city] = {}
            if "satellite" not in data[city]:
                data[city]["satellite"] = {}
            data[city]["satellite"][name] = os.path.join(fp_tmp, f)
    for f in os.listdir(fp_tmp):
        if "footprint" in f:
            temp = f.split(" (footprint)")[0]
            city, name = temp.split("@")
            if city not in data:
                data[city] = {}
            if "footprint" not in data[city]:
                data[city]["footprint"] = {}
            data[city]["footprint"][name] = os.path.join(fp_tmp, f)

    # combine the images
    images = {}
    cities = sorted(data.keys())
    for city in cities:
        for name in data[city]["satellite"].keys():
            im_sat = cv.imread(data[city]["satellite"][name])
            im_fpt = cv.imread(data[city]["footprint"][name])
            im_concat = cv.hconcat([im_sat, im_fpt])
            im_concat = cv.copyMakeBorder(
                im_concat, 5, 5, 5, 5, cv.BORDER_CONSTANT, value = [0, 0, 0]
            )
            images[name] = im_concat

    # plot
    fig, axs = plt.subplots(6, 3, figsize = (12.5, 14.5), 
                            constrained_layout = True)
    for n, (k, v) in enumerate(images.items()):
        k = "La Défense" if k == "La Defense" else k
        r, c = n // 3, n % 3
        axs[r, c].imshow(cv.cvtColor(v, cv.COLOR_BGR2RGB))
        axs[r, c].set_title(k, fontsize = 12, fontweight = "bold")
        axs[r, c].axis("off")
        axs[r, c].set_aspect("equal")
    fig.savefig(fp_out, dpi = 144, bbox_inches = "tight", pad_inches = 0)


# ----------------------------------------------------------------------- #
# take a snapshot of the city center
def process_city(processing, pqt, city, h, w, scaling, fp_dir, fp_tmp):

    # set the path
    fp_src = os.path.join(fp_dir, "data", "geodata", "center", 
                          f"{city}.gpkg")
    
    # get the information of the center layers
    info = {}
    layer_src = QgsVectorLayer(fp_src, "temporary", "ogr")
    layer_sub = layer_src.dataProvider().subLayers()
    for s in layer_sub:
        layer_name = s.split('!!::!!')[1]
        layer = QgsVectorLayer(
            f"{fp_src}|layername={layer_name}", "temporary", "ogr"
        )
        extent = pqt.convert_to_crs3857(
            QgsGeometry.fromRect(layer.extent()), 
            layer.crs().authid()
        ).boundingBox()
        attrs, geoms, temps = [], [], []
        for f in layer.getFeatures():
            attr, geom = f.attributeMap(), f.geometry()
            attr.pop("fid", None)
            geom = pqt.convert_to_crs3857(geom, layer.crs().authid())
            attrs, geoms = attrs + [attr], geoms + [geom]
            temps.append(pqt.create_layer_from_attr_geom(
                [attr], [geom], crs = "EPSG:3857"
            ))
        data = {
            "extent": extent,
            "layers": temps,
            "colors": [eval(x["rgb"]) for x in attrs]
        }
        info[unidecode(layer_name)] = data

    # export footprint images
    for name in info.keys():
        fp_out = os.path.join(fp_tmp, f"{city}@{name} (footprint).png")
        if not os.path.exists(fp_out):
            pqt.layer_to_image(
                layer = info[name]["layers"],
                output_path = fp_out,
                w = w,
                h = h,
                extent = info[name]["extent"],
                s = scaling,
                fill_color = info[name]["colors"],
                outline_color = info[name]["colors"],
                outline_width = [0.1 for _ in info[name]["colors"]],
                marker_color = info[name]["colors"],
                marker_size = [2 for _ in info[name]["colors"]]
            )
    
    # export satellite images
    for name in info.keys():
        fp_out = os.path.join(fp_tmp, f"{city}@{name} (satellite).png")
        if not os.path.exists(fp_out):
            pqt.export_basemap(
                output_path = fp_out,
                extent = info[name]["extent"],
                basemap = "ESRI Satellite",
                w = w,
                h = h,
                s = scaling
            )


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--jnl", type = str, default = "ncomms",
                        help = "journal title")
    parser.add_argument("--doc", type = str, default = "appendix",
                        help = "document type")
    parser.add_argument("--shape", type = str, default = "1000x1000",
                        help = "shape of the exported images")
    parser.add_argument("--scaling", type = float, default = 1,
                        help = "scaling factor for the exported images")
    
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

    # disable the GUI for remote execution
    if "SSH_CONNECTION" in os.environ:
        os.environ["QT_QPA_PLATFORM"] = "offscreen"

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

    # global settings
    plt.rc("font", family = "Arial")

    # main function
    main(config, args, processing, pqt)

    # remove the provider and layer registries from memory
    qgis_app.exitQgis()
