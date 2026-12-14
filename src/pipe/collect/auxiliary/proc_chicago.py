# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script collects the auxiliary building data for Chicago, Illinois: 
- Government open data portal
- Cook County assessor
"""

import os
import configparser
import argparse
import requests
import subprocess
import shutil
import json
import time

from qgis.core import *
from tqdm import tqdm
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from util_download import tqdm_downloader
from util_format import align_format


# ----------------------------------------------------------------------- #
# download the building footprint data from the Chicago Data Portal
def download_building_footprints(config, args, processing, pqt):

    # get the argument
    city = args.city
    # set the path
    fp_dld = os.path.join(config.get("path", ".tmp"), "download",
                          "municipality", city, "building_footprints")
    fp_key = os.path.join(config.get("path", "res"), "private", 
                          "portal.json")
    fp_wsp = os.path.join(config.get("path", ".tmp"), "sandbox",
                          "collection", "auxiliary", city)
    fp_dmp = os.path.join(fp_wsp, "inputs")
    fp_raw = os.path.join(fp_dld, "building_footprints.geojson")
    fp_pkg = os.path.join(fp_dmp, "building_footprints.gpkg")
    # create the necessary folders
    for f in [fp_dld, fp_wsp, fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    if all([os.path.exists(f) for f in [fp_raw, fp_pkg]]):
        print("Building footprints data collection completed.")
        return

    # get the api key
    with open(fp_key, "r") as f:
        data = json.load(f)
        app_token = data["socrata"]["app_token"]

    # set the request url and parameters
    domain = "data.cityofchicago.org"
    identifier = "syp8-uezg"
    parameters = {"accessType": "DOWNLOAD", "app_token": app_token}
    url = f"https://{domain}/api/v3/views/{identifier}/query.geojson"
    url = url + "?" + "&".join([f"{k}={v}" for k, v in parameters.items()])
    # request the data
    if not os.path.exists(fp_raw):
        tqdm_downloader(url, fp_raw)
    # format conversion: GeoJSON to GPKG
    cmd = ["ogr2ogr", "-progress", "-f", "GPKG", fp_pkg, fp_raw]
    if not os.path.exists(fp_pkg):
        subprocess.run(cmd, check = True)


# ----------------------------------------------------------------------- #
# download the building attributes from the Cook County Data Portal
def download_building_attributes(config, args, processing, pqt, tag):

    # get the argument
    city = args.city
    num_workers = args.num_workers
    fn = {"res": "residential", "com": "commercial"}[tag]
    # set the path
    fp_dld = os.path.join(config.get("path", ".tmp"), "download", 
                          "municipality", city, "cook_county_assessor", fn)
    fp_key = os.path.join(config.get("path", "res"), "private", 
                          "portal.json")
    fp_wsp = os.path.join(config.get("path", ".tmp"), "sandbox",
                          "collection", "auxiliary", city)
    fp_dmp = os.path.join(fp_wsp, "inputs")
    fp_out = os.path.join(fp_dmp, f"cca_{fn}.json")
    # create the necessary folders
    for f in [fp_dld, fp_wsp, fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    # skip the process if the file already exists
    if os.path.exists(fp_out):
        print(f"Cook County Assessor data collection ({tag}) completed.")
        return

    # get the api key
    with open(fp_key, "r") as f:
        data = json.load(f)
        app_token = data["socrata"]["app_token"]

    # set the request url and parameters
    page_size = 10000
    domain = "datacatalog.cookcountyil.gov"
    identifier = {"res": "3r7i-mrz4", "com": "csik-bsws"}[tag]
    parameters = {"pageNumber": "TBD", "pageSize": page_size, 
                  "app_token": app_token}
    url = f"https://{domain}/api/v3/views/{identifier}/query.json"
    url = url + "?" + "&".join([f"{k}={v}" for k, v in parameters.items()])
    # get total row count
    response = requests.get(f"https://{domain}/api/views/{identifier}")
    response.raise_for_status()
    metadata = response.json()
    count = int(metadata["columns"][0]["cachedContents"].get("count"))

    # iterate through the pages and download the data
    if num_workers == 1:
        for i in tqdm(range(1, (count // page_size) + 2)):
            url_page = url.replace("TBD", str(i))
            fp_raw = os.path.join(fp_dld, f"page_{i}.json")
            if not os.path.exists(fp_raw):
                tqdm_downloader(url_page, fp_raw, progress = False)
    else:
        with ThreadPoolExecutor(max_workers = num_workers) as executor:
            futures = []
            for i in range(1, (count // page_size) + 2):
                url_page = url.replace("TBD", str(i))
                fp_raw = os.path.join(fp_dld, f"page_{i}.json")
                if not os.path.exists(fp_raw):
                    futures.append(executor.submit(
                        tqdm_downloader, url_page, fp_raw, False)
                    )
            for future in tqdm(as_completed(futures), total = len(futures)):
                future.result()

    # extract the assessor data
    info = {}
    for i in tqdm(os.listdir(fp_dld)):
        if not i.endswith(".json"):
            continue
        with open(os.path.join(fp_dld, i), "r") as f:
            data = json.load(f)
            for d in data:
                r = refactor_row(d, tag)
                if r is not None:
                    if r["pin"] not in info:
                        info[r["pin"]] = {"year": [], "type": []}
                    for k in ["year", "type"]:
                        info[r["pin"]][k].append(r[k])
    pins = list(info.keys())
    if num_workers == 1:
        coords, batch_size = {}, 500
        for start in tqdm(range(0, len(pins), batch_size)):
            batch = pins[start:start + batch_size]
            coords.update(pins_to_coords(batch, app_token))
    else:
        with ThreadPoolExecutor(max_workers = num_workers) as executor:
            futures, batch_size = [], 500
            for start in range(0, len(pins), batch_size):
                batch = pins[start:start + batch_size]
                futures.append(executor.submit(
                    pins_to_coords, batch, app_token)
                )
            coords = {}
            for future in tqdm(as_completed(futures), total = len(futures)):
                coords.update(future.result())
    for pin, coord in coords.items():
        info[pin]["lon"] = coord["lon"]
        info[pin]["lat"] = coord["lat"]
    with open(fp_out, "w") as f:
        json.dump(info, f, indent = 4)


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
    fp_dmp = os.path.join(fp_wsp, "intermediates")
    fp_pkg = os.path.join(fp_wsp, "inputs", "building_footprints.gpkg")
    fp_cca = os.path.join(fp_dmp, "step1_conversion.gpkg")
    fp_val = os.path.join(fp_dmp, "step2_validation.gpkg")
    fp_sin = os.path.join(fp_dmp, "step3_single.gpkg")
    fp_ext = os.path.join(fp_dmp, "step4_extraction.gpkg")
    fp_ctr = os.path.join(fp_dmp, "step5_centroid.gpkg")
    fp_mat = os.path.join(fp_dmp, "step6_matching.gpkg")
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

    # create a GeoPackage file for assessor data
    if not os.path.exists(fp_cca):
        print("Step [1/6]: Converting assessor data to GeoPackage...")
        points = {}
        for tag in ["residential", "commercial"]:
            fp = os.path.join(fp_wsp, "inputs", f"cca_{tag}.json")
            with open(fp, "r") as f:
                data = json.load(f)
                for pin, info in tqdm(data.items()):
                    lon, lat = info.get("lon"), info.get("lat")
                    if lon is None or lat is None:
                        continue
                    if (lon, lat) not in points:
                        points[(lon, lat)] = {"year": [], "type": []}
                    for k in ["year", "type"]:
                        points[(lon, lat)][k].extend(info[k])
        attrs, geoms = [], []
        for (lon, lat), info in points.items():
            attr = {
                "year": Counter(info["year"]).most_common(1)[0][0],
                "type": Counter(info["type"]).most_common(1)[0][0].title()
            }
            geom = QgsGeometry.fromPointXY(QgsPointXY(lon, lat))
            attrs.append(attr)
            geoms.append(geom)
        pqt.layer_to_geopackage(
            pqt.create_layer_from_attr_geom(attrs, geoms, wkb = "Point"), 
            fp_cca, crs = "EPSG:4326"
        )

    # validate the geometry of buildings
    if not os.path.exists(fp_val):
        print("Step [2/6]: Validating building geometries...")
        feedback = pqt.setup_progress_bar_feedback()
        tool = "native:checkvalidity"
        para = {"INPUT_LAYER": fp_pkg, "METHOD": 2, "VALID_OUTPUT": fp_val}
        processing.run(tool, para, feedback = feedback)

    # multipolygons to polygons
    if not os.path.exists(fp_sin):
        print("Step [3/6]: Converting multipolygons to polygons...")
        feedback = pqt.setup_progress_bar_feedback()
        tool = "native:multiparttosingleparts"
        para = {"INPUT": fp_val, "OUTPUT": fp_sin}
        processing.run(tool, para, feedback = feedback)

    # extract the building footprints based on city boundary
    if not os.path.exists(fp_ext):
        print("Step [4/6]: Extracting buildings within city boundary...")
        feedback = pqt.setup_progress_bar_feedback()
        tool = "native:extractbylocation"
        para = {"INPUT": fp_sin, "PREDICATE": [6], "INTERSECT": fp_cit,
                "OUTPUT": fp_ext}
        processing.run(tool, para, feedback = feedback)

    # create a centroid layer for the building footprints
    if not os.path.exists(fp_ctr):
        print("Step [5/6]: Creating centroids for buildings...")
        feedback = pqt.setup_progress_bar_feedback()
        tool = "native:centroids"
        para = {"INPUT": fp_ext, "ALL_PARTS": False, "OUTPUT": fp_ctr}
        processing.run(tool, para, feedback = feedback)

    # match the coordinates of building footprints and attributes
    if not os.path.exists(fp_mat):
        print("Step [6/6]: Matching building footprints and attributes...")
        layer_ext = QgsVectorLayer(fp_ext, "temporary", "ogr")
        layer_cca = QgsVectorLayer(fp_cca, "temporary", "ogr")
        layer_ctr = QgsVectorLayer(fp_ctr, "temporary", "ogr")
        index_cca = QgsSpatialIndex(layer_cca.getFeatures())
        count_ctr = layer_ctr.featureCount()
        attrs, geoms = [], []
        for f_ctr in tqdm(layer_ctr.getFeatures(), total = count_ctr):
            attr_ctr, geom_ctr = f_ctr.attributeMap(), f_ctr.geometry()
            temp = {"type": "", "year": "", "height": ""}
            if attr_ctr["year_built"] != "0":
                temp["year"] = attr_ctr["year_built"]
            if attr_ctr["stories"] != "0":
                temp["height"] = int(attr_ctr["stories"]) * 3.0
            # nearest neighbor search for records
            pt_bld = geom_ctr.asPoint()
            neighbors = index_cca.nearestNeighbor(pt_bld, 1)
            if neighbors != []:
                f_cca = layer_cca.getFeature(neighbors[0])
                attr_cca, geom_cca = f_cca.attributeMap(), f_cca.geometry()
                pt_ref = geom_cca.asPoint()
                if qda.measureLine(pt_bld, pt_ref) <= threshold:
                    if temp["year"] == "" and attr_cca["year"] is not None:
                        temp["year"] = attr_cca["year"]
                    if temp["type"] == "" and attr_cca["type"] is not None:
                        temp["type"] = attr_cca["type"]
            attrs.append(temp)
            geoms.append(layer_ext.getFeature(f_ctr.id()).geometry())
        pqt.layer_to_geopackage(
            pqt.create_layer_from_attr_geom(attrs, geoms), 
            fp_mat, crs = "EPSG:4326"
        )

    # copy the final output to the target folder
    shutil.copy(fp_mat, fp_out)


# ----------------------------------------------------------------------- #
# refactor the row of assessor data to extract relevant information
def refactor_row(row, tag):
    # initialize the info dictionary
    info = {"pin": None, "year": None, "type": None}
    # determine the PIN
    for k in ["pin", "keypin", "pins"]:
        p = row.get(k)
        if p is not None:
            break
    if "-" in p:
        p = p.replace("-", "")
    if " " in p:
        p = p.split(" ")[0]
    assert len(p) == 14, f"Invalid PIN: {p}"
    info["pin"] = p
    # determine the year
    for k in ["char_yrblt", "yearbuilt"]:
        if k in row:
            info["year"] = int(float(row[k]))
            break
    # determine the property type
    if tag == "commercial":
        info["type"] = row.get("property_type_use", None)
    else:
        info["type"] = tag
    # check if the information is valid
    if all([v is not None for v in info.values()]):
        return info
    else:
        return None


# ----------------------------------------------------------------------- #
# convert a list of PINs to their corresponding coordinates
def pins_to_coords(pins, app_token, batch_size = 500):
    results = {}
    headers = {"X-App-Token": app_token}
    url = (
        "https://datacatalog.cookcountyil.gov/"
        "resource/pabr-t5kh.json"
    )
    pin_list = ",".join(f"'{pin}'" for pin in pins)
    params = {
        "$select": "pin,lat,lon",
        "$where": f"pin IN ({pin_list})",
        "$limit": batch_size
    }
    while True:
        try:
            response = requests.get(
                url, params = params, headers = headers, 
                timeout = 60
            )
            response.raise_for_status()
            data = response.json()
            for row in data:
                lon, lat = row.get("lon"), row.get("lat")
                results[row["pin"]] = {
                    "lon": float(lon) if lon else None,
                    "lat": float(lat) if lat else None
                }
            break
        except requests.exceptions.RequestException as e:
            print(f"Request failed: {e}. Retrying...")
            time.sleep(5)  # Wait for 5 seconds before retrying
    return results


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = "Chicago",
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
        if args.city in ["Chicago"]:
            download_building_footprints(config, args, processing, pqt)
            download_building_attributes(config, args, processing, pqt, "res")
            download_building_attributes(config, args, processing, pqt, "com")
            match_coordinates(config, args, processing, pqt)
            align_format(config, args, processing, pqt)
        else:
            print(f"{args.city} is not supported.")
    finally:
        shutdown_qgis(qgis_app)
