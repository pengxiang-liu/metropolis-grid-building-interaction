# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script is used to export the generator information for the target city.
"""

import os
import sys
import configparser
import argparse
import tempfile
import requests
import re
import numpy as np

from zipfile import ZipFile
from qgis.core import *
from qgis.PyQt.QtCore import QMetaType


# ----------------------------------------------------------------------- #
# export generator data
def export_generator(config, args, processing, pqt):

    # get the arguments
    city = args.city
    # set the path
    fp_tmp = os.path.join(config.get("path", ".tmp"), "trash",
                          next(tempfile._get_candidate_names()))
    fp_wri = os.path.join(config.get("path", ".tmp"), "sandbox", 
                          "collection", "wri")
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_bnd = os.path.join(fp_dir, "collection", "boundary", f"{city}.geojson")
    fp_zip = os.path.join(fp_wri, "global_power_plant_database.zip")
    fp_gpp = os.path.join(fp_wri, "global_power_plant_database.csv")
    fp_cit = os.path.join(config.get("path", "misc"), "cities.csv")
    fp_dmp = os.path.join(fp_dir, "decoration", "geodata")
    fp_out = os.path.join(fp_dmp, "generator.gpkg")
    for f in [fp_tmp, fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    
    def parse_version(text: str):
        if not text:
            return (-1, -1, -1)
        m = re.search(r"Version\s+(\d+)\.(\d+)\.(\d+)", text, re.IGNORECASE)
        if not m:
            return (-1, -1, -1)
        return tuple(map(int, m.groups()))
    
    # download the WRI power plant data
    if not os.path.exists(fp_zip):
        api = "https://datasets.wri.org/api/3/action/package_show?id=" \
              "global-power-plant-database"
        metadata = requests.get(api).json()
        resource = metadata["result"]["resources"]
        database = max(
            [r for r in resource if r.get("format") == "ZIP"], 
            key = lambda r: parse_version(r.get("name", ""))
        )
        url = database["url"]
        with requests.get(url, stream = True, timeout = 120) as resp:
            resp.raise_for_status()
            with open(fp_zip, "wb") as f:
                for chunk in resp.iter_content(chunk_size = 8192):
                    if chunk:
                        f.write(chunk)
    
    # unzip the data
    with ZipFile(fp_zip, "r") as zf:
        if not os.path.exists(fp_gpp):
            zf.extract("global_power_plant_database.csv", fp_wri)

    # setup the colors
    fuel_rgba = {
        "Coal": "#719AAC",
        "Gas": "#B6B3D6",
        "Waste": "#E29135",
        "Oil": "#B8DBB3",
        "Hydro": "#94C6CD",
        "Nuclear": "#72B063",
        "Biomass": "#DAD7E9",
        "Wind": "#213555",
        "Solar": "#4A4F7E",
        "Geothermal": "#D8C4B6",
    }
    
    # marker size based on capacity
    def capacity_to_size(cap):
        match cap:
            case _ if cap <= 10:
                return 1
            case _ if 10 < cap <= 100:
                return 2
            case _ if 100 < cap <= 500:
                return 3
            case _ if 500 < cap <= 1000:
                return 4
            case _ if cap > 1000:
                return 5
    
    # filter power plants by country code
    df_cit = pd.read_csv(fp_cit)
    df_cit = df_cit[df_cit["city_ascii"] == city].iloc[0]
    country_code = df_cit["country_code"]
    df_gpp = pd.read_csv(fp_gpp, low_memory = False)
    df_gpp = df_gpp[df_gpp["country"].isin(country_code.split("/"))]
    assert len(df_gpp) > 0, "No power plant data found."

    # get enlarged city bounding box
    fp_rep = os.path.join(fp_tmp, "boundary_reprojected.gpkg")
    processing.run("native:reprojectlayer", {
        'INPUT': fp_bnd,
        'TARGET_CRS': "EPSG:3857",
        'OUTPUT': fp_rep
    })
    fp_box = os.path.join(fp_tmp, "boundary_box.gpkg")
    processing.run("native:boundingboxes", {
        'INPUT': fp_rep,
        'OUTPUT': fp_box
    })
    fp_buf = os.path.join(fp_tmp, "boundary_box_buffered.gpkg")
    processing.run("native:buffer", {
        'INPUT': fp_box,
        'DISTANCE': 5000,
        'SEGMENTS': 5,
        'END_CAP_STYLE': 0,
        'JOIN_STYLE': 1,
        'MITER_LIMIT': 2,
        'DISSOLVE': False,
        'SEPARATE_DISJOINT': False,
        'OUTPUT': fp_buf
    })
    fp_mec = os.path.join(fp_tmp, "boundary_circle.gpkg")
    processing.run("qgis:minimumboundinggeometry", {
        'INPUT': fp_buf, 
        'FIELD': '', 
        'TYPE': 2, 
        'OUTPUT': fp_mec
    })
    fp_end = os.path.join(fp_tmp, "boundary_circle_reprojected.gpkg")
    processing.run("native:reprojectlayer", {
        'INPUT': fp_mec,
        'TARGET_CRS': "EPSG:4326",
        'OUTPUT': fp_end
    })

    # load the bounding circle geometry
    vlayer_end = QgsVectorLayer(fp_end, "boundary", "ogr")
    circle_bnd = vlayer_end.getFeature(1)

    # filter the power plants within the bounding circle
    position, geoms, attrs = [], [], []
    for i in df_gpp.index:
        row = df_gpp.loc[i]
        lon, lat = row["longitude"], row["latitude"]
        point = QgsPointXY(lon, lat)
        if circle_bnd.geometry().contains(point):
            if (lon, lat) not in position:
                if row["primary_fuel"] not in fuel_rgba:
                    continue
                position.append((lon, lat))
                geom = QgsGeometry.fromPointXY(point)
                geoms.append(geom)
                attrs.append({
                    "name": row["name"],
                    "source": row["primary_fuel"],
                    "capacity": float(row["capacity_mw"]),
                    "color": fuel_rgba[row["primary_fuel"]],
                    "size": capacity_to_size(float(row["capacity_mw"]))
                })
            else:
                idx = position.index((lon, lat))
                attrs[idx]["capacity"] += float(row["capacity_mw"])
                attrs[idx]["size"] = capacity_to_size(attrs[idx]["capacity"])
    
    # create layer from attributes and geometry
    layer = pqt.create_layer_from_attr_geom(attrs, geoms, wkb = "Point")
    pqt.layer_to_geopackage(layer, fp_out)


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = "Hong_Kong",
                        help = "city name")
    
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
    export_generator(config, args, processing, pqt)

    # remove the provider and layer registries from memory
    qgis_app.exitQgis()