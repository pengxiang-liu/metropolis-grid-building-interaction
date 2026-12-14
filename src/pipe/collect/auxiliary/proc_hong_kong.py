# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script collects the auxiliary building data for Hong Kong, China:
- Common Spatial Data Infrastructure (CSDI) data portal
"""

import os
import configparser
import argparse
import subprocess
import zipfile
import shutil

from qgis.core import *
from tqdm import tqdm
from datetime import datetime
from util_download import tqdm_downloader
from util_format import align_format


# ----------------------------------------------------------------------- #
# download building footprint from the HKCSDI data portal
def download_building_footprints(config, args, processing, pqt):

    # get the argument
    city = args.city
    # set the path
    fp_dld = os.path.join(config.get("path", ".tmp"), "download",
                          "municipality", city, "CSDI building footprints")
    fp_wsp = os.path.join(config.get("path", ".tmp"), "sandbox",
                          "collection", "auxiliary", city)
    fp_dmp = os.path.join(fp_wsp, "inputs")
    fp_raw = os.path.join(fp_dld, "building_footprints.geojson")
    fp_out = os.path.join(fp_dmp, "building_footprints.gpkg")
    for f in [fp_dld, fp_wsp, fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)

    # download the data from the HKCSDI data portal
    domain = "https://portal.csdi.gov.hk"
    params = {"dataset_id": "landsd_rcd_1637211194312_35158", 
              "format": "geojson", 
              "layer_name": "Building"}
    url = f"{domain}/csdi-webpage/file-api?"
    url += "&".join(f"{k}={v}" for k, v in params.items())
    if not os.path.exists(fp_raw):
        tqdm_downloader(url, fp_raw)
    # format conversion: GeoJSON to GPKG
    if not os.path.exists(fp_out):
        cmd = ["ogr2ogr", "-progress", "-f", "GPKG", fp_out, fp_raw]
        subprocess.run(cmd, check = True)


# ----------------------------------------------------------------------- #
# download building attributes from the HKCSDI data portal
def download_building_attributes(config, args, processing, pqt):

    # get the argument
    city = args.city
    # set the path
    fp_dld = os.path.join(config.get("path", ".tmp"), "download",
                          "municipality", city, "CSDI building records")
    fp_wsp = os.path.join(config.get("path", ".tmp"), "sandbox",
                          "collection", "auxiliary", city)
    fp_dmp = os.path.join(fp_wsp, "inputs")
    fp_raw = os.path.join(fp_dld, "building_records.zip")
    fp_csv = os.path.join(fp_dld, "building_records.csv")
    fp_out = os.path.join(fp_dmp, "building_records.gpkg")
    for f in [fp_dld, fp_wsp, fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)

    # download the data from the HKCSDI data portal
    url = "https://static.csdi.gov.hk/csdi-webpage/download/"\
          "0e55c533715b5da3ae0ca6e6024e90b4/csv"
    if not os.path.exists(fp_raw):
        tqdm_downloader(url, fp_raw)
    if not os.path.exists(fp_csv):
        with zipfile.ZipFile(fp_raw, "r") as zip_ref:
            name = zip_ref.namelist()[0]
            zip_ref.extract(name, fp_wsp)
            os.rename(os.path.join(fp_wsp, name), fp_csv)

    # convert to geopackage format
    if not os.path.exists(fp_out):
        print("Creating point layer for building records...")
        attrs, geoms = [], []
        df = pd.read_csv(fp_csv)
        for i, row in tqdm(df.iterrows(), total = df.shape[0]):
            lon, lat = row["GeometryLongitude"], row["GeometryLatitude"]
            attrs.append(row.to_dict())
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
    fp_pkg = os.path.join(fp_wsp, "inputs", "building_footprints.gpkg")
    fp_rec = os.path.join(fp_wsp, "inputs", "building_records.gpkg")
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

    # validate the building geometries
    if not os.path.exists(fp_val):
        print("Step [1/4]: Validating building geometries...")
        feedback = pqt.setup_progress_bar_feedback()
        tool = "native:checkvalidity"
        para = {"INPUT_LAYER": fp_pkg, "METHOD": 2, "VALID_OUTPUT": fp_val}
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
        layer_rec = QgsVectorLayer(fp_rec, "temporary", "ogr")
        layer_ctr = QgsVectorLayer(fp_ctr, "temporary", "ogr")
        index_rec = QgsSpatialIndex(layer_rec.getFeatures())
        count_ctr = layer_ctr.featureCount()
        attrs, geoms = [], []
        for f_ctr in tqdm(layer_ctr.getFeatures(), total = count_ctr):
            attr_ctr, geom_ctr = f_ctr.attributeMap(), f_ctr.geometry()
            temp = {"type": "", "year": "", "height": ""}
            # height calculation
            ht_t, ht_b = attr_ctr["TopHeight"], attr_ctr["BaseHeight"]
            if ht_t is not None and ht_b is not None:
                if float(ht_t) - float(ht_b) > 0:
                    temp["height"] = round(float(ht_t) - float(ht_b), 1)
            # nearest neighbor search for records
            pt_ctr = geom_ctr.asPoint()
            neighbors = index_rec.nearestNeighbor(pt_ctr, 1)
            if neighbors != []:
                f_rec = layer_rec.getFeature(neighbors[0])
                attr_rec, geom_rec = f_rec.attributeMap(), f_rec.geometry()
                pt_ref = geom_rec.asPoint()
                if qda.measureLine(pt_ctr, pt_ref) <= threshold:
                    if attr_rec["NSEARCH5_E"] != "nan":
                        temp["type"] = attr_rec["NSEARCH5_E"]
                    if attr_rec["NSEARCH3_E"] != "nan":
                        temp["year"] = datetime.strptime(
                            attr_rec["NSEARCH3_E"], "%Y-%m-%d"
                        ).year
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
    parser.add_argument("--city", type = str, default = "Hong_Kong",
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
        if args.city in ["Hong_Kong"]:
            download_building_footprints(config, args, processing, pqt)
            download_building_attributes(config, args, processing, pqt)
            match_coordinates(config, args, processing, pqt)
            align_format(config, args, processing, pqt)
        else:
            print(f"{args.city} is not supported.")
    finally:
        shutdown_qgis(qgis_app)
