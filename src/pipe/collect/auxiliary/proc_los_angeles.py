# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script collects the auxiliary building data for Los Angeles, US:
- Government open data portal
- LA County assessor
"""

import os
import configparser
import argparse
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
# download the building footprint data from the LA County GIS data portal
def download_building_footprints(config, args, processing, pqt):

    # get the argument
    city = args.city
    # set the path
    fp_dld = os.path.join(config.get("path", ".tmp"), "download",
                          "municipality", city, "Building Outlines")
    fp_wsp = os.path.join(config.get("path", ".tmp"), "sandbox",
                          "collection", "auxiliary", city)
    fp_zip = os.path.join(fp_dld, "LARIAC6_Buildings_2020.gdb.zip")
    fp_gdb = os.path.join(fp_dld, "LARIAC6_Buildings_2020.gdb")
    fp_dmp = os.path.join(fp_wsp, "inputs")
    fp_out = os.path.join(fp_dmp, "building_footprints.gpkg")
    for f in [fp_dld, fp_wsp, fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    # skip the process if the file already exists
    if os.path.exists(fp_out):
        print("Building footprints data collection completed.")
        return

    # download the data archive
    domain = "https://apps.gis.lacounty.gov"
    target = "LARIAC6_Buildings_2020.gdb.zip"
    url = f"{domain}/static/hub/lariac_documents/LARIAC6/{target}"
    if not os.path.exists(fp_zip):
        print("Downloading the building footprints data...")
        tqdm_downloader(url, fp_zip)
    with ZipFile(fp_zip, "r") as zip_ref:
        zip_ref.extractall(fp_dld)

    # convert the GDB file to GeoPackage
    if not os.path.exists(fp_out):
        print("Converting the GDB file to GeoPackage...")
        cmd = ["ogr2ogr", "-f", "GPKG", "-t_srs", "EPSG:4326", 
               fp_out, fp_gdb, "LARIAC6_BUILDINGS_2020",
               "-nlt", "CONVERT_TO_LINEAR", "-nlt", "PROMOTE_TO_MULTI"]
        subprocess.run(cmd, check = True)


# ----------------------------------------------------------------------- #
# download the building attribute data from the LA County assessor
def download_building_attributes(config, args, processing, pqt):

    city = args.city
    # set the path
    fp_dld = os.path.join(config.get("path", ".tmp"), "download",
                          "municipality", city, "Assessor Parcel Data")
    fp_wsp = os.path.join(config.get("path", ".tmp"), "sandbox",
                          "collection", "auxiliary", city)
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_bnd = os.path.join(fp_dir, "collection", "boundary")
    fp_cit = os.path.join(fp_bnd, f"{city}.geojson")
    fp_zip = os.path.join(fp_dld, "Assessor_Parcels.zip")
    fp_csv = os.path.join(fp_dld, "Assessor_Parcels.csv")
    fp_dmp = os.path.join(fp_wsp, "inputs")
    fp_out = os.path.join(fp_dmp, "assessor_parcels.gpkg")
    for f in [fp_dld, fp_wsp, fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    # skip the process if the file already exists
    if os.path.exists(fp_out):
        print("Assessor parcel data collection completed.")
        return

    # download the data archive
    domain = "https://apps.gis.lacounty.gov"
    target = "Assessor_Parcel_Roll_2021_2025.zip"
    url = f"{domain}/static/hub/Assessor/{target}"
    if not os.path.exists(fp_zip):
        print("Downloading the assessor parcel data...")
        tqdm_downloader(url, fp_zip)

    # extract the data archive
    if not os.path.exists(fp_csv):
        with ZipFile(fp_zip, "r") as zip_ref:
            for fp in zip_ref.namelist():
                fn = os.path.split(fp)[-1]
                if fn != "Parcel_Data_0.csv":
                    continue
                with zip_ref.open(fp) as source:
                    with open(os.path.join(fp_dld, "Assessor_Parcels.csv"), 
                              "wb") as target:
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
            lon = row["Location Longitude"]
            lat = row["Location Latitude"]
            if pd.isna(lon) or pd.isna(lat):
                continue
            if not (x_min <= lon <= x_max and y_min <= lat <= y_max):
                continue
            point = QgsGeometry.fromPointXY(QgsPointXY(lon, lat))
            if not boundary.contains(point):
                continue
            # filter by key-value pairs
            data = {}
            keys_type = ["Use Code 1st Digit", "Use Code 2nd Digit"]
            keys_year = ["Year Built"]
            for k in keys_type:
                if not pd.isna(row[k]):
                    if row[k].strip() != "" and row[k] != "(missing)":
                        data[k] = str(row[k])
            for k in keys_year:
                if not pd.isna(row[k]):
                    if 1000 <= int(row[k]) <= 2030:
                        data[k] = str(int(row[k]))
            if len(data) == 0:
                continue
            if (lon, lat) not in info:
                info[(lon, lat)] = {"type": [], "year": []}
            info[(lon, lat)]["type"].append(
                ", ".join([data[k] for k in keys_type if k in data])
            )
            info[(lon, lat)]["year"].append(
                ", ".join([data[k] for k in keys_year if k in data])
            )

    # convert to geopackage
    attrs, geoms = [], []
    for (lon, lat), v in tqdm(info.items(), leave = False):
        attr = {"type": None, "year": None}
        if len(v["type"]) > 0:
            attr["type"] = Counter(v["type"]).most_common(1)[0][0]
        if len(v["year"]) > 0:
            attr["year"] = Counter(v["year"]).most_common(1)[0][0]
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
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_bnd = os.path.join(fp_dir, "collection", "boundary")
    fp_cit = os.path.join(fp_bnd, f"{city}.geojson")
    fp_bld = os.path.join(fp_wsp, "inputs", "building_footprints.gpkg")
    fp_pts = os.path.join(fp_wsp, "inputs", "assessor_parcels.gpkg")
    fp_dmp = os.path.join(fp_wsp, "intermediates")
    fp_val = os.path.join(fp_dmp, "step1_validation.gpkg")
    fp_ext = os.path.join(fp_dmp, "step2_extraction.gpkg")
    fp_ctr = os.path.join(fp_dmp, "step3_centroid.gpkg")
    fp_mat = os.path.join(fp_dmp, "step4_matching.gpkg")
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

    # validation
    if not os.path.exists(fp_val):
        print("Step [1/4]: Validating building geometries...")
        feedback = pqt.setup_progress_bar_feedback()
        tool = "native:checkvalidity"
        para = {"INPUT_LAYER": fp_bld, "METHOD": 2, "VALID_OUTPUT": fp_val}
        processing.run(tool, para, feedback = feedback)

    # extract the building footprints based on city boundary
    if not os.path.exists(fp_ext):
        print("Step [2/4]: Extracting buildings from city boundary...")
        feedback = pqt.setup_progress_bar_feedback()
        tool = "native:extractbylocation"
        para = {"INPUT": fp_val, "PREDICATE": [6], "INTERSECT": fp_cit,
                "OUTPUT": fp_ext}
        processing.run(tool, para, feedback = feedback)

    # create centroid layer for buildings
    if not os.path.exists(fp_ctr):
        print("Step [3/4]: Creating centroids for buildings...")
        feedback = pqt.setup_progress_bar_feedback()
        tool = "native:centroids"
        para = {"INPUT": fp_ext, "ALL_PARTS": False, "OUTPUT": fp_ctr}
        processing.run(tool, para, feedback = feedback)

    # match the coordinates of building footprints and attributes
    if not os.path.exists(fp_mat):
        print("Step [4/4]: Matching building footprints and attributes...")
        layer_ext = QgsVectorLayer(fp_ext, "temporary", "ogr")
        layer_pts = QgsVectorLayer(fp_pts, "temporary", "ogr")
        layer_ctr = QgsVectorLayer(fp_ctr, "temporary", "ogr")
        index_pts = QgsSpatialIndex(layer_pts.getFeatures())
        count_ctr = layer_ctr.featureCount()
        attrs, geoms = [], []
        for f_ctr in tqdm(layer_ctr.getFeatures(), total = count_ctr):
            attr_ctr, geom_ctr = f_ctr.attributeMap(), f_ctr.geometry()
            temp = {"type": "", "year": "", "height": ""}
            # convert height from US survey feet to meters
            ht = attr_ctr["HEIGHT"]
            if ht is not None:
                ht = float(ht)
                if np.isfinite(ht) and ht > 0:
                    temp["height"] = round(ht * 1200 / 3937, 1)
            # nearest neighbor search
            pt_ctr = geom_ctr.asPoint()
            neighbors = index_pts.nearestNeighbor(pt_ctr, 1)
            if neighbors != []:
                f_pts = layer_pts.getFeature(neighbors[0])
                attr_pts, geom_pts = f_pts.attributeMap(), f_pts.geometry()
                pt_ref = geom_pts.asPoint()
                if qda.measureLine(pt_ctr, pt_ref) <= threshold:
                    if attr_pts["type"] is not None:
                        temp["type"] = str(attr_pts["type"])
                    if attr_pts["year"] is not None:
                        temp["year"] = str(attr_pts["year"])
            # append the attributes and geometries
            attrs.append(temp)
            geoms.append(layer_ext.getFeature(f_ctr.id()).geometry())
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
    parser.add_argument("--city", type = str, default = "Los_Angeles",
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
        if args.city in ["Los_Angeles"]:
            download_building_footprints(config, args, processing, pqt)
            download_building_attributes(config, args, processing, pqt)
            match_coordinates(config, args, processing, pqt)
            align_format(config, args, processing, pqt)
        else:
            print(f"{args.city} is not supported.")
    finally:
        shutdown_qgis(qgis_app)
