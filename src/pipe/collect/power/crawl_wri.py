# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script crawls the World Resources Institute (WRI) database for the 
power-related features in the city.
"""

import os
import configparser
import argparse
import requests
import re

from qgis.core import *
from zipfile import ZipFile


# ----------------------------------------------------------------------- #
# crawl the WRI database
def crawl_wri(config, args, processing, pqt):

    # get the argument
    city = args.city
    distance = args.distance
    # set the path
    fp_tmp = os.path.join(config.get("path", ".tmp"), "sandbox", 
                          "collection", "wri", city)
    fp_csv = os.path.join(config.get("path", "misc"), "cities.csv")
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_col = os.path.join(fp_dir, "collection")
    fp_bnd = os.path.join(fp_col, "boundary", f"{city}.geojson")
    fp_dmp = os.path.join(fp_col, "power", "wri")
    for f in [fp_tmp, fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    
    # read the city info
    df_csv = pd.read_csv(fp_csv)
    df_row = df_csv[df_csv["city_ascii"] == args.city].iloc[0]

    # crawl the data
    download_power_plant(processing, pqt, distance, df_row, fp_bnd, 
                         fp_tmp, fp_dmp)


# ----------------------------------------------------------------------- #
# download the power plant data
def download_power_plant(processing, pqt, distance, df_row, fp_bnd, 
                         fp_tmp, fp_dmp):

    # set the path
    filename = "global_power_plant_database"
    fp_wri = os.path.abspath(os.path.join(fp_tmp, ".."))
    fp_zip = os.path.join(fp_wri, f"{filename}.zip")
    fp_csv = os.path.join(fp_wri, f"{filename}.csv")
    fp_out = os.path.join(fp_dmp, f"{filename}.gpkg")
    if os.path.exists(fp_out):
        print("WRI power data have already been collected.")
        return

    # download the data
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
    if not os.path.exists(fp_csv):
        with ZipFile(fp_zip, "r") as zf:
            zf.extract(f"{filename}.csv", fp_wri)
    
    # filter power plants by country code
    df = pd.read_csv(fp_csv, low_memory = False)
    df = df[df["country"].isin(df_row["country_code"].split("/"))]
    assert len(df) > 0, "No power plant data found."

    # re-project the boundary
    fp_rep = os.path.join(fp_tmp, "boundary_reprojected.gpkg")
    if not os.path.exists(fp_rep):
        tool = "native:reprojectlayer"
        para = {"INPUT": fp_bnd, "OUTPUT": fp_rep, "TARGET_CRS": "EPSG:3857"}
        processing.run(tool, para)
    
    # buffer the boundary
    fp_buf = os.path.join(fp_tmp, "boundary_buffered.gpkg")
    if not os.path.exists(fp_buf):
        tool = "native:buffer"
        para = {"INPUT": fp_rep, "OUTPUT": fp_buf, "DISTANCE": distance}
        processing.run(tool, para)

    # read the buffered boundary
    layer = QgsVectorLayer(fp_buf, "boundary", "ogr")
    boundary = pqt.convert_to_crs4326(
        layer.getFeature(1).geometry(), original_crs = "EPSG:3857"
    )

    # GPP data
    geoms, attrs = [], []
    for i in df.index:
        df_row = df.loc[i]
        lon, lat = df_row["longitude"], df_row["latitude"]
        point = QgsPointXY(lon, lat)
        if boundary.contains(point):
            geoms.append(QgsGeometry.fromPointXY(point))
            attrs.append({
                "uid": "gpp_" + df_row["gppd_idnr"].lower(),
                "name": df_row["name"],
                "source": df_row["primary_fuel"].lower(),
                "capacity": str(df_row["capacity_mw"]) + " MW"
            })
    # save the data
    pqt.layer_to_geopackage(
        pqt.create_layer_from_attr_geom(attrs, geoms, wkb = "Point"),
        fp_out, crs = "EPSG:4326"
    )


# ----------------------------------------------------------------------- #
# parse the version from the text
def parse_version(text: str):
    if not text:
        return (-1, -1, -1)
    m = re.search(r"Version\s+(\d+)\.(\d+)\.(\d+)", text, re.IGNORECASE)
    if not m:
        return (-1, -1, -1)
    return tuple(map(int, m.groups()))


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = "Hong_Kong",
                        help = "city name")
    parser.add_argument("--distance", type = float, default = 50000,
                        help = "buffer distance (m)")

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
        crawl_wri(config, args, processing, pqt)
    finally:
        shutdown_qgis(qgis_app)
