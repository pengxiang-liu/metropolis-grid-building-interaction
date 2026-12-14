# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script collects the auxiliary building data for Paris, France:
- BDNB: Base de Données Nationale des Bâtiments)
"""

import os
import configparser
import argparse
import requests
import shutil
import numpy as np

from qgis.core import *
from tqdm import tqdm
from zipfile import ZipFile
from html.parser import HTMLParser
from urllib.parse import urljoin, urlparse
from util_download import tqdm_downloader
from util_format import align_format


# ----------------------------------------------------------------------- #
# download the spatial data from the BDNB dataset
def download_spatial_data(config, args, processing, pqt):

    # get the argument
    city = args.city
    # set the path
    fp_dld = os.path.join(config.get("path", ".tmp"), "download",
                          "municipality", city, "BDNB")
    fp_wsp = os.path.join(config.get("path", ".tmp"), "sandbox",
                          "collection", "auxiliary", city)
    fp_dmp = os.path.join(fp_wsp, "inputs")
    fp_fpt = os.path.join(fp_dmp, "building_footprints.gpkg")
    fp_atr = os.path.join(fp_dmp, "building_attributes.csv")
    for f in [fp_dld, fp_wsp, fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    # skip the process if the file already exists
    if os.path.exists(fp_fpt) and os.path.exists(fp_atr):
        print(f"BDNB data for {city} has already been downloaded.")
        return

    # download the BDNB dataset
    departments = ("75", "91", "92", "93", "94", "95")
    page_url = "https://bdnb.io/archives_data/bdnb_millesime_2026_02_a/"

    # define a custom HTML parser to extract links from the page
    class LinkParser(HTMLParser):
        def __init__(self):
            super().__init__()
            self.links = []

        def handle_starttag(self, tag, attrs):
            if tag == "a":
                href = dict(attrs).get("href")
                if href:
                    self.links.append(urljoin(page_url, href))
    # get the page content and parse the links
    with requests.get(page_url, timeout = (30, 120)) as response:
        response.raise_for_status()
        parser = LinkParser()
        parser.feed(response.text)

    # resolve every department before starting any large downloads.
    urls = []
    for department in departments:
        suffix = f"_dep{department}_gpkg.zip"
        matches = sorted({url for url in parser.links
                          if urlparse(url).path.endswith(suffix)})
        if len(matches) != 1:
            raise RuntimeError(f"Expected one GPKG archive for department "
                               f"{department}, found {len(matches)}.")
        urls.append(matches[0])

    # download the GPKG archives and extract the GPKG members
    for department, url in zip(departments, urls):
        fp_zip = os.path.join(fp_dld, os.path.basename(urlparse(url).path))
        if not os.path.isfile(fp_zip):
            print(f"Downloading BDNB department {department}...")
            fp_tmp = fp_zip + ".part"
            tqdm_downloader(url, fp_tmp)
            # check the archive before marking the download complete.
            with ZipFile(fp_tmp) as archive:
                if archive.testzip() is not None:
                    raise RuntimeError(f"Corrupt BDNB archive: {fp_tmp}")
            os.replace(fp_tmp, fp_zip)

        # extract only GPKG members, using department folders to avoid 
        # duplicate member names.
        fp_dep = os.path.join(fp_dld, f"dep_{department}")
        os.makedirs(fp_dep, exist_ok = True)
        with ZipFile(fp_zip) as archive:
            members = [member for member in archive.infolist()
                       if not member.is_dir()
                       and member.filename.lower().endswith(".gpkg")]
            if not members:
                raise RuntimeError(f"No GPKG file found in {fp_zip}.")
            names = [os.path.basename(m.filename.replace("\\", "/"))
                     for m in members]
            if len(set(names)) != len(names):
                raise RuntimeError(f"Duplicate filenames in {fp_zip}.")
            for member, name in zip(members, names):
                fp_pkg = os.path.join(fp_dep, name)
                if (os.path.isfile(fp_pkg)
                        and os.path.getsize(fp_pkg) == member.file_size):
                    continue
                fp_tmp = fp_pkg + ".part"
                with archive.open(member) as src, open(fp_tmp, "wb") as dst:
                    shutil.copyfileobj(src, dst, length = 1024 ** 2)
                os.replace(fp_tmp, fp_pkg)

    # merge the GPKG files into a single GPKG file
    layers = []
    for department in departments:
        fp = os.path.join(fp_dld, f"dep_{department}", "bdnb.gpkg")
        layers.append(f"{fp}|layername=batiment_construction")
    if not os.path.exists(fp_fpt):
        print("Merging building footprints...")
        feedback = pqt.setup_progress_bar_feedback()
        tool = "native:mergevectorlayers"
        para = {"LAYERS": layers, 
                "CRS": QgsCoordinateReferenceSystem("EPSG:4326"),
                "ADD_SOURCE_FIELDS": False, 
                "OUTPUT": fp_fpt}
        processing.run(tool, para, feedback = feedback)

    # extract the building attributes from the GPKG file
    if not os.path.exists(fp_atr):
        data = []
        keys = {
            "batiment_groupe_id": "building_group_id", 
            "usage_principal_bdnb_open": "type",
            "ffo_bat_annee_construction": "year",
            "bdtopo_bat_hauteur_mean": "height_avg",
            "bdtopo_bat_max_hauteur": "height_max",
            "ffo_bat_nb_niveau": "num_floors",
        }
        for department in tqdm(departments):
            fp = os.path.join(fp_dld, f"dep_{department}", "bdnb.gpkg")
            fp = fp + "|layername=batiment_groupe_compile"
            layer = QgsVectorLayer(fp, "temporary", "ogr")
            total = layer.featureCount()
            assert layer.isValid(), f"Failed to load layer: {fp}"
            for f in tqdm(layer.getFeatures(), total = total, leave = False):
                data.append({v: f[k] for k, v in keys.items()})
        df = pd.DataFrame(data)
        df.to_csv(fp_atr, index = False, encoding = "utf-8-sig")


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
    fp_atr = os.path.join(fp_wsp, "inputs", "building_attributes.csv")
    fp_dmp = os.path.join(fp_wsp, "intermediates")
    fp_val = os.path.join(fp_dmp, "step1_validation.gpkg")
    fp_ext = os.path.join(fp_dmp, "step2_extraction.gpkg")
    fp_mat = os.path.join(fp_dmp, "step3_matching.gpkg")
    fp_out = os.path.join(fp_wsp, "building.gpkg")
    for f in [fp_wsp, fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    # skip the process if the file already exists
    if os.path.exists(fp_out):
        print("Building footprint-attribute matching completed.")
        return

    # validation
    if not os.path.exists(fp_val):
        print("Step [1/3]: Validating building geometries...")
        feedback = pqt.setup_progress_bar_feedback()
        tool = "native:checkvalidity"
        para = {"INPUT_LAYER": fp_fpt, "METHOD": 2, "VALID_OUTPUT": fp_val}
        processing.run(tool, para, feedback = feedback)

    # extract the building footprints based on city boundary
    if not os.path.exists(fp_ext):
        print("Step [2/3]: Extracting buildings from city boundary...")
        feedback = pqt.setup_progress_bar_feedback()
        tool = "native:extractbylocation"
        para = {"INPUT": fp_val, "PREDICATE": [6], "INTERSECT": fp_cit,
                "OUTPUT": fp_ext}
        processing.run(tool, para, feedback = feedback)

    # match the coordinates of building footprints and attributes
    if not os.path.exists(fp_mat):
        print("Step [3/3]: Matching building footprints and attributes...")
        df = pd.read_csv(fp_atr, index_col = 0, encoding = "utf-8-sig")
        index = set(df.index)
        layer = QgsVectorLayer(fp_ext, "temporary", "ogr")
        total = layer.featureCount()
        attrs, geoms = [], []
        for f in tqdm(layer.getFeatures(), total = total):
            attr_ext, geom_ext = f.attributeMap(), f.geometry()
            temp = {"type": "", "year": "", "height": ""}
            # update height
            if attr_ext["fictive_hauteur_cstr"] is False:
                if attr_ext["hauteur"] is not None:
                    temp["height"] = round(attr_ext["hauteur"], 1)
            assert attr_ext["batiment_groupe_id"] in index, "Wrong ID"
            row = df.loc[attr_ext["batiment_groupe_id"]]
            # update type and year
            if not pd.isna(row["type"]):
                temp["type"] = {
                    "Résidentiel individuel": "Single-family residential",
                    "Résidentiel collectif": "Multi-family residential",
                    "Tertiaire": "Tertiary",
                    "Secondaire": "Secondary",
                    "Primaire": "Primary",
                    "Dépendance": "Outbuilding",
                    "Indifférencié": "Unclassified"
                }[row["type"]]
            # update year
            if not pd.isna(row["year"]):
                temp["year"] = str(int(row["year"]))
            # update height
            if temp["height"] == "":
                if row[["height_avg", "height_max"]].notna().all():
                    if np.isclose(row["height_avg"], row["height_max"]):
                        temp["height"] = round(row["height_avg"], 1)
                elif not pd.isna(row["num_floors"]):
                    temp["height"] = round(row["num_floors"] * 3, 1)
            attrs.append(temp)
            geoms.append(geom_ext)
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
    parser.add_argument("--city", type = str, default = "Paris",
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
        if args.city in ["Paris"]:
            download_spatial_data(config, args, processing, pqt)
            match_coordinates(config, args, processing, pqt)
            align_format(config, args, processing, pqt)
        else:
            print(f"{args.city} is not supported.")
    finally:
        shutdown_qgis(qgis_app)
