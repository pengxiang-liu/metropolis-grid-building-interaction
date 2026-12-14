# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script collects the auxiliary building data for Toronto, Canada:
- Topographic mapping building outlines
- Building Permit (2000-2016 and 2017-now)
- Toronto Building Construction Dates (Pre-1901 - 2003)
- RentSafeTO's Apartment Building Evaluations
"""

import os
import re
import configparser
import argparse
import requests
import subprocess
import shutil
import csv
import numpy as np

from qgis.core import *
from tqdm import tqdm
from collections import Counter
from util_download import tqdm_downloader
from util_format import align_format


# ----------------------------------------------------------------------- #
# download topographic mapping building outlines
def download_building_footprints(config, args, processing, pqt):

    # get the argument
    city = args.city
    # set the path
    fp_dld = os.path.join(config.get("path", ".tmp"), "download",
                          "municipality", city, "Topographic Mapping")
    fp_wsp = os.path.join(config.get("path", ".tmp"), "sandbox",
                          "collection", "auxiliary", city)
    fp_dmp = os.path.join(fp_wsp, "inputs")
    fp_raw = os.path.join(fp_dld, "building_footprints.gpkg")
    fp_out = os.path.join(fp_dmp, "building_footprints.gpkg")
    for f in [fp_dld, fp_wsp, fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    if os.path.exists(fp_out):
        return

    # download and extract the File
    if not os.path.exists(fp_raw):
        target = "Building Outlines - 4326.gpkg"
        params = {"id": "topographic-mapping-building-outlines"}
        query_open_toronto(target, params, fp_raw)

    # convert the format
    if not os.path.exists(fp_out):
        cmd = ["ogr2ogr", "-progress", "-f", "GPKG", "-t_srs", "EPSG:4326",
               fp_out, fp_raw]
        subprocess.run(cmd, check = True)


# ----------------------------------------------------------------------- #
# download building attribute data from the Toronto Open Data Portal
def download_building_permits(config, args, processing, pqt):

    # get the argument
    city = args.city
    # set the path
    fp_dld = os.path.join(config.get("path", ".tmp"), "download",
                          "municipality", city, "Building Permits")
    fp_wsp = os.path.join(config.get("path", ".tmp"), "sandbox",
                          "collection", "auxiliary", city)
    fp_dmp = os.path.join(fp_wsp, "inputs")
    fp_adr = os.path.join(fp_dld, "building_addresses.gpkg")
    fp_bp1 = os.path.join(fp_dld, "building_permit_2000_to_2016.csv")
    fp_bp2 = os.path.join(fp_dld, "building_permit_2017_to_2026.csv")
    fp_out = os.path.join(fp_dmp, "building_permits.gpkg")
    for f in [fp_dld, fp_wsp, fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    if os.path.exists(fp_out):
        return

    # download Toronto address points for geocoding and matching
    if not os.path.exists(fp_adr):
        target = "Address Points - 4326.gpkg"
        params = {"id": "address-points-municipal-toronto-one-address-repository"}
        query_open_toronto(target, params, fp_adr)
    # index address points once; permit GEO_ID refers to ADDRESS_POINT_ID,
    # not ADDRESS_ID. The downloaded address layer uses EPSG:4326.
    layer_adr = QgsVectorLayer(fp_adr, "temporary", "ogr")
    if not layer_adr.isValid():
        raise RuntimeError(f"Cannot load address points: {fp_adr}")
    if layer_adr.fields().indexFromName("ADDRESS_POINT_ID") < 0:
        raise RuntimeError("Address points are missing ADDRESS_POINT_ID")
    geocoding = {}
    for f in tqdm(layer_adr.getFeatures(), total = layer_adr.featureCount()):
        attr, geom = f.attributeMap(), f.geometry()
        geo_id = attr["ADDRESS_POINT_ID"]
        if QgsVariantUtils.isNull(geo_id) or geom.isNull() or geom.isEmpty():
            continue
        # The OAR stores individual addresses as single-part MultiPoints.
        point = geom.asMultiPoint()[0] if geom.isMultipart() else geom.asPoint()
        geocoding[int(geo_id)] = QgsPointXY(point)

    # initialize a list to store the attributes and geometries
    attrs, geoms = [], []

    # download and merge both cleared building permit CSV resources
    permits = [
        ("Cleared Permits 2000 to 2016", fp_bp1),
        ("Cleared Building Permits since 2017.csv", fp_bp2)
    ]
    for target, fp_csv in permits:
        if not os.path.exists(fp_csv):
            params = {"id": "building-permits-cleared-permits"}
            query_open_toronto(target, params, fp_csv)
        with open(fp_csv, "r", encoding = "utf-8-sig", newline = "") as f:
            reader = csv.reader(f)
            next(reader, None)  # skip the header row
            total_rows = sum(1 for row in reader if row)
        chunk_size = 10 ** 5
        total_iter = np.ceil(total_rows / chunk_size)
        # read as strings to preserve IDs and handle blanks consistently.
        for n, chunk in enumerate(
            pd.read_csv(fp_csv, dtype = str, keep_default_na = False,
                        chunksize = chunk_size)
        ):
            print(f"Processing {os.path.basename(fp_csv)}: "
                  f"chunk {n + 1}/{int(total_iter)}...")
            geo_ids = pd.to_numeric(chunk["GEO_ID"].str.strip(), errors = "coerce")
            # both CSVs use ISO dates, but the older file includes a time.
            years = pd.to_datetime(
                chunk["COMPLETED_DATE"].str.strip().str[:10],
                format = "%Y-%m-%d", errors = "coerce"
            ).dt.year
            skipped = 0
            for i, row in tqdm(chunk.iterrows(), total = chunk.shape[0]):
                geo_id = geo_ids.loc[i]
                if pd.isna(geo_id) or geo_id not in geocoding:
                    skipped += 1
                    continue
                use_type = next((
                    row[k].strip()
                    for k in ["PROPOSED_USE", "STRUCTURE_TYPE", "CURRENT_USE"]
                    if row[k].strip().casefold() not in {"", "same", "n/a"}
                ), "")
                use_type = re.sub(r"\bsfd\b", "Single-Family Dwelling",
                                  use_type, flags = re.IGNORECASE)
                # Completion of alterations/services does not date the building.
                # For new buildings, permit completion is a construction-year proxy.
                bld_year = ""
                if row["WORK"].strip().casefold() == "new building":
                    if pd.notna(years.loc[i]):
                        bld_year = str(int(years.loc[i]))
                attrs.append({"type": use_type, "year": bld_year})
                geoms.append(QgsGeometry.fromPointXY(geocoding[geo_id]))
            if skipped:
                print(f"skipped {skipped} unmatched GEO_IDs in chunk.")

    # format conversion
    if not os.path.exists(fp_out):
        print("Converting to GPKG format...")
        pqt.layer_to_geopackage(
            pqt.create_layer_from_attr_geom(attrs, geoms, wkb = "Point"),
            fp_out, crs = "EPSG:4326"
        )


# ----------------------------------------------------------------------- #
# download building construction dates
def download_building_construction_dates(config, args, processing, pqt):

    # get the argument
    city = args.city
    # set the path
    fp_dld = os.path.join(config.get("path", ".tmp"), "download",
                          "municipality", city, "Building Construction Dates")
    fp_wsp = os.path.join(config.get("path", ".tmp"), "sandbox",
                          "collection", "auxiliary", city)
    fp_dmp = os.path.join(fp_wsp, "inputs")
    fp_zip = os.path.join(fp_dld, "building_construction_dates.zip")
    fp_pkg = os.path.join(fp_dld, "building_construction_dates.gpkg")
    fp_out = os.path.join(fp_dmp, "building_construction_dates.gpkg")
    for f in [fp_dld, fp_wsp, fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    if os.path.exists(fp_out):
        return

    # download and merge "Building Construction Dates" datasets
    if not os.path.exists(fp_zip):
        url = "https://borealisdata.ca/api/access/datafile/330146"
        tqdm_downloader(url, fp_zip)

    # unzip the downloaded file if the shapefile does not exist
    if not os.path.exists(fp_pkg):
        cmd = ["ogr2ogr", "-f", "GPKG", "-t_srs", "EPSG:4326", 
               "-nlt", "PROMOTE_TO_MULTI", "-progress", 
               fp_pkg, "/vsizip/" + fp_zip]
        subprocess.run(cmd)

    # read the shapefile and convert to GPKG format
    if not os.path.exists(fp_out):
        attrs, geoms = [], []
        layer = QgsVectorLayer(fp_pkg, "temporary", "ogr")
        for f in tqdm(layer.getFeatures(), total = layer.featureCount()):
            attr, geom = f.attributeMap(), f.geometry()
            if geom.isNull() or geom.isEmpty():
                continue
            if attr["Class_name"] == "Roads":
                continue
            attrs.append(attr)
            geoms.append(geom.makeValid())
        pqt.layer_to_geopackage(
            pqt.create_layer_from_attr_geom(attrs, geoms),
            fp_out, crs = "EPSG:4326"
        )


# ----------------------------------------------------------------------- #
# download RentSafeTO's Apartment Building Evaluations
def download_building_evaluations(config, args, processing, pqt):

    # get the argument
    city = args.city
    # set the path
    fp_dld = os.path.join(config.get("path", ".tmp"), "download",
                          "municipality", city, "Building Evaluations")
    fp_wsp = os.path.join(config.get("path", ".tmp"), "sandbox",
                          "collection", "auxiliary", city)
    fp_dmp = os.path.join(fp_wsp, "inputs")
    fp_raw = os.path.join(fp_dld, "building_evaluations.csv")
    fp_out = os.path.join(fp_dmp, "building_evaluations.gpkg")
    for f in [fp_dld, fp_wsp, fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    if os.path.exists(fp_out):
        return

    # download and merge "Apartment Building Evaluations" datasets
    if not os.path.exists(fp_raw):
        target = "Apartment Building Evaluations 2023 - current.csv"
        params = {"id": "apartment-building-evaluation"}
        query_open_toronto(target, params, fp_raw)

    # convert to GPKG format
    if not os.path.exists(fp_out):
        attrs, geoms = [], []
        df_raw = pd.read_csv(fp_raw)
        for i, row in tqdm(df_raw.iterrows(), total = df_raw.shape[0]):
            lon, lat = row["LONGITUDE"], row["LATITUDE"]
            use_type = "Apartments"
            bld_year = ""
            if pd.notna(row["YEAR BUILT"]):
                bld_year = str(int(row["YEAR BUILT"]))
            attrs.append({"type": use_type, "year": bld_year})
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
    fp_fpt = os.path.join(fp_wsp, "inputs", "building_footprints.gpkg")
    fp_con = os.path.join(fp_wsp, "inputs", "building_construction_dates.gpkg")
    fp_per = os.path.join(fp_wsp, "inputs", "building_permits.gpkg")
    fp_eva = os.path.join(fp_wsp, "inputs", "building_evaluations.gpkg")
    fp_dmp = os.path.join(fp_wsp, "intermediates")
    fp_val = os.path.join(fp_dmp, "step1_validation.gpkg")
    fp_ext = os.path.join(fp_dmp, "step2_extraction.gpkg")
    fp_int = os.path.join(fp_dmp, "step3_intersection.gpkg")
    fp_ctr = os.path.join(fp_dmp, "step4_centroids.gpkg")
    fp_mat = os.path.join(fp_dmp, "step5_matching.gpkg")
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
        print("Step [1/5]: Validating building geometries...")
        feedback = pqt.setup_progress_bar_feedback()
        tool = "native:checkvalidity"
        para = {"INPUT_LAYER": fp_fpt, "METHOD": 2, "VALID_OUTPUT": fp_val}
        processing.run(tool, para, feedback = feedback)

    # extract the building footprints based on city boundary
    if not os.path.exists(fp_ext):
        print("Step [2/5]: Extracting buildings from city boundary...")
        feedback = pqt.setup_progress_bar_feedback()
        tool = "native:extractbylocation"
        para = {"INPUT": fp_val, "PREDICATE": [6], "INTERSECT": fp_cit,
                "OUTPUT": fp_ext}
        processing.run(tool, para, feedback = feedback)

    # intersect the building footprints with construction dates
    if not os.path.exists(fp_int):
        print("Step [3/5]: Intersecting building footprints...")
        feedback = pqt.setup_progress_bar_feedback()
        tool = "native:intersection"
        para = {"INPUT": fp_ext, "OVERLAY": fp_con, "OUTPUT": fp_int}
        processing.run(tool, para, feedback = feedback)

    # create centroid layer for buildings
    if not os.path.exists(fp_ctr):
        print("Step [4/5]: Creating centroids for buildings...")
        feedback = pqt.setup_progress_bar_feedback()
        tool = "native:centroids"
        para = {"INPUT": fp_ext, "ALL_PARTS": False, "OUTPUT": fp_ctr}
        processing.run(tool, para, feedback = feedback)

    # match the coordinates of building footprints and attributes
    if not os.path.exists(fp_mat):
        print("Step [5/5]: Matching building footprints and attributes...")
        layer_ext = QgsVectorLayer(fp_ext, "temporary", "ogr")
        layer_ctr = QgsVectorLayer(fp_ctr, "temporary", "ogr")
        layer_eva = QgsVectorLayer(fp_eva, "temporary", "ogr")
        layer_per = QgsVectorLayer(fp_per, "temporary", "ogr")
        index_eva = QgsSpatialIndex(layer_eva.getFeatures())
        index_per = QgsSpatialIndex(layer_per.getFeatures())
        count_ctr = layer_ctr.featureCount()
        attrs, geoms = {}, {}
        # process centroids with nearest neighbor search
        for f_ctr in tqdm(layer_ctr.getFeatures(), total = count_ctr):
            attr_ctr, geom_ctr = f_ctr.attributeMap(), f_ctr.geometry()
            i = attr_ctr["_id"]
            temp = {"type": "", "year": "", "height": ""}
            # height
            ht = attr_ctr.get("DERIVED_HEIGHT")
            if ht is not None and ht != "None":
                v = round(float(ht), 1)
                temp["height"] = v if v > 2.5 else ""
            # nearest neighbor search
            pt_ctr = geom_ctr.asPoint()
            # merge building evaluation attributes
            eva_ids = index_eva.nearestNeighbor(pt_ctr, 1)
            if eva_ids != []:
                f_eva = layer_eva.getFeature(eva_ids[0])
                attr_eva, geom_eva = f_eva.attributeMap(), f_eva.geometry()
                pt_eva = geom_eva.asPoint()
                if qda.measureLine(pt_ctr, pt_eva) <= threshold:
                    for k in ["type", "year"]:
                        if temp[k] == "":
                            temp[k] = attr_eva[k]
            # merge building permit attributes
            per_ids = index_per.nearestNeighbor(pt_ctr, 1)
            if per_ids != []:
                f_per = layer_per.getFeature(per_ids[0])
                attr_per, geom_per = f_per.attributeMap(), f_per.geometry()
                pt_per = geom_per.asPoint()
                if qda.measureLine(pt_ctr, pt_per) <= threshold:
                    for k in ["type", "year"]:
                        if temp[k] == "":
                            temp[k] = attr_per[k]
            # append the attributes and geometries
            attrs[i] = temp
            geoms[i] = layer_ext.getFeature(f_ctr.id()).geometry()
        # update with intersection information
        layer_int = QgsVectorLayer(fp_int, "temporary", "ogr")
        total_int = layer_int.featureCount()
        info = {}
        for f_int in tqdm(layer_int.getFeatures(), total = total_int):
            attr_int, geom_int = f_int.attributeMap(), f_int.geometry()
            if attr_int["_id"] not in info:
                info[attr_int["_id"]] = []
            info[attr_int["_id"]].append(attr_int["Class_name"])
        for k, v in tqdm(info.items()):
            data = Counter(v).most_common(1)[0][0]
            if attrs[k]["year"] == "":
                if data != "Pre-1901":
                    v = str(sum(int(i) for i in data.split("-")) // 2)
                else:
                    v = "1900"
                attrs[k]["year"] = v
        # save the matched building footprints and attributes
        pqt.layer_to_geopackage(
            pqt.create_layer_from_attr_geom(
                list(attrs.values()), list(geoms.values())
            ),
            fp_mat, crs = "EPSG:4326"
        )

    # copy the final output to the target folder
    shutil.copy(fp_mat, fp_out)


# ----------------------------------------------------------------------- #
# query a resource from the Toronto Open Data Portal
def query_open_toronto(target, params, fp_out):

    domain = "ckan0.cf.opendata.inter.prod-toronto.ca/"
    access = "api/3/action/package_show"
    response = requests.get(f"https://{domain}{access}", params = params)
    metadata = response.json()
    resource = next(
        (r for r in metadata["result"].get("resources", [])
            if r.get("name", "").casefold() == target.casefold()),
        None
    )
    if resource is None or not resource.get("url"):
        raise RuntimeError(f"Resource not found: {target}")
    url = resource["url"]
    tqdm_downloader(url, fp_out)


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = "Toronto",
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
        if args.city in ["Toronto"]:
            download_building_footprints(config, args, processing, pqt)
            download_building_permits(config, args, processing, pqt)
            download_building_construction_dates(config, args, processing, pqt)
            download_building_evaluations(config, args, processing, pqt)
            match_coordinates(config, args, processing, pqt)
            align_format(config, args, processing, pqt)
        else:
            print(f"{args.city} is not supported.")
    finally:
        shutdown_qgis(qgis_app)
