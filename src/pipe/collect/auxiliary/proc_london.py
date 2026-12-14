# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script collects the auxiliary building data for London, UK:
- Ordnance Survey OpenMap
- UCL London Building Stock Model (LBSM) v1.0
- Colouring Britain
"""

import os
import configparser
import argparse
import requests
import subprocess
import shutil
import numpy as np

from qgis.core import *
from tqdm import tqdm
from collections import Counter
from zipfile import ZipFile
from util_download import tqdm_downloader
from util_format import align_format


# ----------------------------------------------------------------------- #
# download the building footprints from Ordnance Survey OpenMap database
def download_building_footprints(config, args, processing, pqt):

    # get the argument
    city = args.city
    # set the path
    fp_dld = os.path.join(config.get("path", ".tmp"), "download",
                          "municipality", city, "OS OpenMap")
    fp_wsp = os.path.join(config.get("path", ".tmp"), "sandbox",
                          "collection", "auxiliary", city)
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_bnd = os.path.join(fp_dir, "collection", "boundary")
    fp_cit = os.path.join(fp_bnd, f"{city}.geojson")
    fp_oml = os.path.join(fp_dld, "OpenMapLocal")
    fp_dmp = os.path.join(fp_wsp, "inputs")
    fp_out = os.path.join(fp_dmp, "building_footprints.gpkg")
    for f in [fp_dld, fp_oml, fp_wsp, fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    # skip the process if the file already exists
    if os.path.exists(fp_out):
        print("Building footprints data collection completed.")
        return

    # download the data archive
    for i in ["TL", "TQ"]:
        # set the download url and parameters
        domain = "https://api.os.uk"
        target = "OpenMapLocal"
        params = {"area": i, "format": "ESRI® Shapefile", "redirect": ""}
        url = f"{domain}/downloads/v1/products/{target}/downloads"
        url += "?" + "&".join([f"{k}={v}" for k, v in params.items()])
        fp_zip = os.path.join(fp_dld, f"OpenMapLocal_{i}.zip")
        # download the zip file if it does not exist
        if not os.path.exists(fp_zip):
            print("Downloading building shapefile from Ordnance Survey...")
            tqdm_downloader(url, fp_zip, progress = True)
        # extract the building shapefile from the zip file
        with ZipFile(fp_zip, "r") as zip_ref:
            for fp in zip_ref.namelist():
                fn = os.path.split(fp)[-1]
                if not fn.startswith(f"{i}_Building"):
                    continue
                with zip_ref.open(fp) as source:
                    with open(os.path.join(fp_oml, fn), "wb") as target:
                        target.write(source.read())

    # format conversion and spatial extraction
    for i in ["TL", "TQ"]:
        fp_shp = os.path.join(fp_oml, f"{i}_Building.shp")
        fp_cvt = os.path.join(fp_oml, f"{i}_Converted.gpkg")
        fp_ext = os.path.join(fp_oml, f"{i}_Extracted.gpkg")
        cmd = ["ogr2ogr", "-f", "GPKG", "-t_srs", "EPSG:4326", 
               fp_cvt, fp_shp]
        if not os.path.exists(fp_cvt):
            print(f"{i}: Converting shapefile to geopackage...")
            subprocess.run(cmd, check = True)
        if not os.path.exists(fp_ext):
            print(f"{i}: Extracting features within city boundary...")
            feedback = pqt.setup_progress_bar_feedback()
            tool = "native:extractbylocation"
            para = {"INPUT": fp_cvt, "PREDICATE": [6], "INTERSECT": fp_cit,
                    "OUTPUT": fp_ext}
            processing.run(tool, para, feedback = feedback)

    # merge the extracted building footprints
    if not os.path.exists(fp_out):
        print("Merging the extracted building footprints...")
        feedback = pqt.setup_progress_bar_feedback()
        tool = "native:mergevectorlayers"
        para = {
            "LAYERS": [os.path.join(fp_oml, f"{i}_Extracted.gpkg") 
                       for i in ["TL", "TQ"]],
            "CRS": QgsCoordinateReferenceSystem("EPSG:4326"),
            "ADD_SOURCE_FIELDS": False,
            "OUTPUT": fp_out,
        }
        processing.run(tool, para, feedback = feedback)


# ----------------------------------------------------------------------- #
# download the UCL London Building Stock Model (LBSM) data
def download_building_attributes_lbsm(config, args, processing, pqt):

    # get the argument
    city = args.city
    # set the path
    fp_dld = os.path.join(config.get("path", ".tmp"), "download",
                          "municipality", city, "UCL LBSM")
    fp_wsp = os.path.join(config.get("path", ".tmp"), "sandbox",
                          "collection", "auxiliary", city)
    fp_tab = os.path.join(fp_dld, "tabular")
    fp_geo = os.path.join(fp_dld, "geopackage")
    fp_dmp = os.path.join(fp_wsp, "inputs")
    fp_out = os.path.join(fp_dmp, "building_type&height.gpkg")
    for f in [fp_dld, fp_wsp, fp_tab, fp_geo, fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    # skip the process if the file already exists
    if os.path.exists(fp_out):
        print("LBSM data collection completed.")
        return

    # download the data archive
    domain = "https://data.london.gov.uk"
    target = "296oy"
    url = f"{domain}/api/v3/dataset/{target}"
    meta = requests.get(url).json()
    meta = [r for r in meta["resources"].values() if r["format"] == "csv"]
    for n, r in enumerate(meta):
        print(f"[{n + 1}/{len(meta)}]: {r['title']}...")
        i = r["title"].split(" - ")[1][:-5]
        # download the csv file
        fp_csv = os.path.join(fp_tab, f"{i}.csv")
        if not os.path.exists(fp_csv):
            print(f"Downloading {i} from London DataStore...")
            tqdm_downloader(r["url"], fp_csv, progress = True)
        # read the csv file and convert to geopackage
        fp_pkg = os.path.join(fp_geo, f"{i}.gpkg")
        if os.path.exists(fp_pkg):
            continue
        df_csv = pd.read_csv(fp_csv, dtype = str)
        info = {}
        for _, df in tqdm(df_csv.iterrows(), total = df_csv.shape[0], 
                          leave = False):
            lon, lat = float(df["LONGITUDE"]), float(df["LATITUDE"])
            mc = df["MIX_CLASS"]
            u1 = df["DOMINANT_ND_ACTIVITY_BY_C2_FS"]
            u2 = df["DOMINANT_ND_ACTIVITY_BY_C2_COUNT"]
            ht = df["MEAN_OBJECT_HEIGHT_M"]
            temp = {"type": None, "height": None}
            if not pd.isna(mc):
                if int(mc) >= 7:
                    temp["type"] = "Domestic"
                if int(mc) <= 4:
                    for u in [u1, u2]:
                        if not pd.isna(u):
                            temp["type"] = u
                            break
            if not pd.isna(ht):
                temp["height"] = round(float(ht), 1)
            if all(v is None for v in temp.values()):
                continue
            if (lon, lat) not in info:
                info[(lon, lat)] = {"type": [], "height": []}
            for k, v in temp.items():
                if v is not None:
                    info[(lon, lat)][k].append(v)
        # convert to geopackage
        attrs, geoms = [], []
        for (lon, lat), v in tqdm(info.items(), leave = False):
            attr = {"type": None, "height": None}
            if len(v["type"]) > 0:
                attr["type"] = Counter(v["type"]).most_common(1)[0][0]
            if len(v["height"]) > 0:
                attr["height"] = round(np.mean(v["height"]), 1)
            attrs.append(attr)
            geoms.append(QgsGeometry.fromPointXY(QgsPointXY(lon, lat)))
        pqt.layer_to_geopackage(
            pqt.create_layer_from_attr_geom(attrs, geoms, wkb = "Point"), 
            fp_pkg, crs = "EPSG:4326"
        )

    # merge the extracted building footprints
    if not os.path.exists(fp_out):
        print("Merging the extracted building footprints...")
        feedback = pqt.setup_progress_bar_feedback()
        tool = "native:mergevectorlayers"
        para = {
            "LAYERS": [os.path.join(fp_geo, i) for i in os.listdir(fp_geo) 
                       if i.endswith(".gpkg")],
            "CRS": QgsCoordinateReferenceSystem("EPSG:4326"),
            "ADD_SOURCE_FIELDS": False,
            "OUTPUT": fp_out,
        }
        processing.run(tool, para, feedback = feedback)


# ----------------------------------------------------------------------- #
# download the Colouring Cities Research Programme (CCRP) data
def download_building_attributes_ccrp(config, args, processing, pqt):

    # get the argument
    city = args.city
    # set the path
    fp_dld = os.path.join(config.get("path", ".tmp"), "download",
                          "municipality", city, "Colouring Britain")
    fp_wsp = os.path.join(config.get("path", ".tmp"), "sandbox",
                          "collection", "auxiliary", city)
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_bnd = os.path.join(fp_dir, "collection", "boundary")
    fp_cit = os.path.join(fp_bnd, f"{city}.geojson")
    fp_zip = os.path.join(fp_dld, "colouring_britain.zip")
    fp_csv = os.path.join(fp_dld, "building_attributes.csv")
    fp_dmp = os.path.join(fp_wsp, "inputs")
    fp_out = os.path.join(fp_dmp, "building_year.gpkg")
    for f in [fp_dld, fp_wsp, fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    if os.path.exists(fp_out):
        print("CCRP data collection completed.")
        return

    # download the data archive
    domain = "https://colouringbritain.org"
    target = "data-extract-2026-01-26-05_00_02.zip"
    url = f"{domain}/downloads/{target}"
    if not os.path.exists(fp_zip):
        print("Downloading the data extracts from Colouring Britain...")
        tqdm_downloader(url, fp_zip, progress = True)

    # extract the data archive
    if not os.path.exists(fp_csv):
        with ZipFile(fp_zip, "r") as zip_ref:
            for fp in zip_ref.namelist():
                fn = os.path.split(fp)[-1]
                if fn != "building_attributes.csv":
                    continue
                with zip_ref.open(fp) as source:
                    with open(os.path.join(fp_dld, fn), "wb") as target:
                        target.write(source.read())

    # load the city boundary
    layer = QgsVectorLayer(fp_cit, "temporary", "ogr")
    boundary = layer.getFeature(0).geometry()
    bbox = boundary.boundingBox()
    x_min, x_max = bbox.xMinimum(), bbox.xMaximum()
    y_min, y_max = bbox.yMinimum(), bbox.yMaximum()

    # filter the building attributes for the target city
    with open(fp_csv, "r") as f:
        total_rows = sum(1 for _ in f) - 1
    chunk_size = 10 ** 5
    total_iter = np.ceil(total_rows / chunk_size)
    info = {}
    for chunk in tqdm(
        pd.read_csv(fp_csv, chunksize = chunk_size, low_memory = False), 
        total = total_iter
    ):
        for _, row in tqdm(chunk.iterrows(), total = chunk.shape[0], 
                           leave = False):
            # filter by coordinates
            lon, lat = row["location_longitude"], row["location_latitude"]
            if pd.isna(lon) or pd.isna(lat):
                continue
            if not (x_min <= lon <= x_max and y_min <= lat <= y_max):
                continue
            point = QgsGeometry.fromPointXY(QgsPointXY(lon, lat))
            if not boundary.contains(point):
                continue
            # filter by key-value pairs
            year_exact = row["date_year"]
            year_range = (row["date_lower"], row["date_upper"])
            if pd.isna(year_exact) and any(pd.isna(i) for i in year_range):
                continue
            if (lon, lat) not in info:
                info[(lon, lat)] = {"year_exact": [], "year_range": []}
            if not pd.isna(year_exact):
                info[(lon, lat)]["year_exact"].append(int(year_exact))
            if not any(pd.isna(i) for i in year_range):
                info[(lon, lat)]["year_range"].append(
                    (int(year_range[0]), int(year_range[1]))
                )

    # convert to geopackage
    attrs, geoms = [], []
    for (lon, lat), v in tqdm(info.items(), leave = False):
        attr = {"year_exact": None, "year_range": None}
        if len(v["year_exact"]) > 0:
            attr["year_exact"] = round(np.mean(v["year_exact"]))
        if len(v["year_range"]) > 0:
            lower = round(np.mean([i[0] for i in v["year_range"]]))
            upper = round(np.mean([i[1] for i in v["year_range"]]))
            attr["year_range"] = f"{lower}-{upper}"
        attrs.append(attr)
        geoms.append(QgsGeometry.fromPointXY(QgsPointXY(lon, lat)))
    pqt.layer_to_geopackage(
        pqt.create_layer_from_attr_geom(attrs, geoms, wkb = "Point"), 
        fp_out, crs = "EPSG:4326"
    )


# ----------------------------------------------------------------------- #
# match the coordinates of footprints and attributes geographically
def match_coordinates(config, args, processing, pqt):

    # get the argument
    city = args.city
    threshold = args.threshold
    # set the path
    fp_wsp = os.path.join(config.get("path", ".tmp"), "sandbox", 
                          "collection", "auxiliary", city)
    fp_bld = os.path.join(fp_wsp, "inputs", "building_footprints.gpkg")
    fp_bth = os.path.join(fp_wsp, "inputs", "building_type&height.gpkg")
    fp_byr = os.path.join(fp_wsp, "inputs", "building_year.gpkg")
    fp_dmp = os.path.join(fp_wsp, "intermediates")
    fp_ctr = os.path.join(fp_dmp, "step1_centroid.gpkg")
    fp_mat = os.path.join(fp_dmp, "step2_matching.gpkg")
    fp_out = os.path.join(fp_wsp, "building.gpkg")
    for f in [fp_wsp, fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    # skip the process if the file already exists
    if os.path.exists(fp_out):
        print("Building footprint-attribute matching completed.")
        return

    # define distance-area measurement
    qda = QgsDistanceArea()
    qda.setEllipsoid("WGS84")

    # generate the centroids of building footprints
    if not os.path.exists(fp_ctr):
        print("Step [1/2]: Creating centroids for buildings...")
        feedback = pqt.setup_progress_bar_feedback()
        tool = "native:centroids"
        para = {"INPUT": fp_bld, "ALL_PARTS": False, "OUTPUT": fp_ctr}
        processing.run(tool, para, feedback = feedback)

    # match the coordinates of footprints and attributes
    if not os.path.exists(fp_mat):
        print("Step [2/2]: Matching building footprints and attributes...")
        layer_bld = QgsVectorLayer(fp_bld, "temporary", "ogr")
        layer_ctr = QgsVectorLayer(fp_ctr, "temporary", "ogr")
        layer_bth = QgsVectorLayer(fp_bth, "temporary", "ogr")
        layer_byr = QgsVectorLayer(fp_byr, "temporary", "ogr")
        index_bth = QgsSpatialIndex(layer_bth.getFeatures())
        index_byr = QgsSpatialIndex(layer_byr.getFeatures())
        count_ctr = layer_ctr.featureCount()
        attrs, geoms = [], []
        for f_ctr in tqdm(layer_ctr.getFeatures(), total = count_ctr):
            temp = {"type": "", "year": "", "height": ""}
            pt_ctr = f_ctr.geometry().asPoint()
            # nearest neighbor search for building type and height
            neighbors_bth = index_bth.nearestNeighbor(pt_ctr, 1)
            if len(neighbors_bth) > 0:
                f_bth = layer_bth.getFeature(neighbors_bth[0])
                pt_bth = f_bth.geometry().asPoint()
                if qda.measureLine(pt_ctr, pt_bth) <= threshold:
                    for k in ["type", "height"]:
                        if f_bth[k] != "None":
                            temp[k] = f_bth[k]
            # nearest neighbor search for building year
            neighbors_byr = index_byr.nearestNeighbor(pt_ctr, 1)
            if len(neighbors_byr) > 0:
                f_byr = layer_byr.getFeature(neighbors_byr[0])
                pt_byr = f_byr.geometry().asPoint()
                if qda.measureLine(pt_ctr, pt_byr) <= threshold:
                    if f_byr["year_exact"] != "None":
                        if 1000 <= int(f_byr["year_exact"]) <= 2030:
                            temp["year"] = f_byr["year_exact"]
                    elif f_byr["year_range"] != "None":
                        yr = f_byr["year_range"].split("-")
                        lower, upper = int(yr[0]), int(yr[1])
                        if 1000 <= lower <= 2030 and 1000 <= upper <= 2030:
                            temp["year"] = round((lower + upper) / 2)
            # create the new feature
            attrs.append(temp)
            geoms.append(layer_bld.getFeature(f_ctr.id()).geometry())
        pqt.layer_to_geopackage(
            pqt.create_layer_from_attr_geom(attrs, geoms),
            fp_mat, crs = "EPSG:4326"
        )

    # copy the final output to the target folder
    shutil.copy(fp_mat, fp_out)


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = "London",
                        help = "city name")
    parser.add_argument("--spacing", type = int, default = 1000,
                        help = "H/V spacing of each cell in meters")
    parser.add_argument("--threshold", type = int, default = 20,
                        help = "threshold for location matching (m)")
    parser.add_argument("--num_workers", type = int, default = 4,
                        help = "number of workers for parallel processing")
    
    # parse the arguments and return
    args = parser.parse_args()
    return args


# ----------------------------------------------------------------------- #
# main function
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
        if args.city in ["London"]:
            download_building_footprints(config, args, processing, pqt)
            download_building_attributes_lbsm(config, args, processing, pqt)
            download_building_attributes_ccrp(config, args, processing, pqt)
            match_coordinates(config, args, processing, pqt)
            align_format(config, args, processing, pqt)
        else:
            print(f"{args.city} is not supported.")
    finally:
        shutdown_qgis(qgis_app)
